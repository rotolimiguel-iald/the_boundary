<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 50 de 542 · reading edition, part 50 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 62.554 a 63.889 do um.py; bytes [3563529, 3634128) da fonte (o original exato desta faixa: `curl -L -r 3563529-3634127 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0049.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0051.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0050.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 62554      profileState P Q N (towerPi P a)=tState Q L a := by
 62555    rw [←towerPi_compat hLN a,profile_state_local,tState_tPush]
 62556  
 62557  theorem profile_omega_overlap (P Q : SiteProfile) (N : ℕ) :
 62558      inner ℂ (hOmega P) (profileVector P Q N)=
 62559        (diagonalAffinity (towerW P N) (towerW Q N):ℂ) := by
 62560    change omegaState P (towerPi P (relativeFilter _ _))=_
 62561    rw [omegaState_pi]
 62562    simp only [tState,relativeFilter,Matrix.diagonal_apply_eq,←Complex.ofReal_mul,
 62563      weighted_sqrt_ratio _ _ (towerW_pos P N _) (towerW_pos Q N _).le,
 62564      ←Complex.ofReal_sum,diagonalAffinity]
 62565  
 62566  theorem relative_filter_reverse {ι : Type} [Fintype ι] [DecidableEq ι]
 62567      (p q : ι → ℝ) (hp : ∀ i, 0<p i) (hq : ∀ i, 0<q i) :
 62568      relativeFilter p q*relativeFilter q p=1 := by
 62569    rw [relativeFilter,relativeFilter,Matrix.diagonal_mul_diagonal,←Matrix.diagonal_one]
 62570    congr 1
 62571    funext i
 62572    have he : Real.sqrt (q i/p i)*Real.sqrt (p i/q i)=1 := by
 62573      rw [←Real.sqrt_mul (div_pos (hq i) (hp i)).le]
 62574      have hr : q i/p i*(p i/q i)=1 := by field_simp [ne_of_gt (hp i),ne_of_gt (hq i)]
 62575      rw [hr,Real.sqrt_one]
 62576    exact_mod_cast he
 62577  
 62578  theorem relative_filter_positive {ι : Type} [Fintype ι] [DecidableEq ι]
 62579      (p q : ι → ℝ) (hp : ∀ i, 0<p i) (hq : ∀ i, 0<q i) :
 62580      (relativeFilter p q).PosDef := by
 62581    rw [relativeFilter,Matrix.posDef_diagonal_iff]
 62582    intro i
 62583    exact Complex.zero_lt_real.mpr (Real.sqrt_pos.mpr (div_pos (hq i) (hp i)))
 62584  
 62585  #print axioms relative_filter_self_adjoint
 62586  #print axioms relative_weighted_square
 62587  #print axioms relative_amplitude_product
 62588  #print axioms relative_filter_product
 62589  #print axioms relative_filter_local_state
 62590  #print axioms profile_state_local
 62591  #print axioms profile_state_one
 62592  #print axioms profile_vector_norm
 62593  #print axioms profile_state_marginal
 62594  #print axioms profile_omega_overlap
 62595  #print axioms relative_filter_reverse
 62596  #print axioms relative_filter_positive
 62597  end
 62598  end ChatgptAudit.Profile026
 62599  ''',
 62600      # ===== v317: ENTREGAS 007..023 DA BANCADA CHATGPT (05-06/09/2026) — 113 pedras =====
 62601      # (116 entregues; 3 originais de 013 — NullFrameConstruction, ConstructedScreenAtPoint,
 62602      # NullScreenConstructionControls — colidem com 012 no ROOT (flatNullFrame) e ficam na bancada;
 62603      # as copias Screen013 da 014 sao a versao que coexiste, e sao as contadas.)
 62604      # 007: habitante GLOBAL periodico da esperanca (stationary/periodicExpectationInput habitam
 62605      # ExpectationInput P), tail_not_cyclic, obstrucoes de Borchers (product_borchers_trivial) e da
 62606      # assinatura (single_boost_has_two_signatures: (1,3) e (2,2) — a comparacao com (4,0) NAO
 62607      # seleciona Lorentz sozinha). 008..023 (espontaneas): a camada GEOMETRICA GERAL em carta —
 62608      # reconstrucao tensorial, Levi-Civita, curvatura, Bianchi (1a, 2a, contraida), Einstein
 62609      # geometrico + conservacao, Raychaudhuri, Clausius local <=> balanco nulo de Ricci, telas e
 62610      # congruencias nulas construidas, fluxo geodesico suave, area/calor/Clausius, entropia relativa,
 62611      # dinamica unitaria, covetor de materia. [REAL/INPUT/OPEN]: Clausius, metrica lorentziana, H3
 62612      # dinamico, assinatura, globalizacao seguem INPUT/OPEN. 801 teoremas entregues; 787 contados.
 62613      # Auditoria: hashes 100%; 17/17 auditores; recompilacao independente 116/116 trio.
 62614      "TGLExt/CyclicExpectationObstruction.lean":
 62615  r'''-- ---------------------------------------------------------------------
 62616  -- PEDRA DA BANCADA CHATGPT — ENTREGA_007 (05-06/09/2026), transposta em 06/09/2026
 62617  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 62618  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 62619  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 62620  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 62621  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 62622  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 62623  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 62624  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 62625  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 62626  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 62627  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 62628  -- ---------------------------------------------------------------------
 62629  import TGLExt.TracialCentralizerExpectation
 62630  
 62631  set_option autoImplicit false
 62632  namespace ChatgptAudit
 62633  open TGLExt
 62634  noncomputable section
 62635  variable {P : SiteProfile}
 62636  
 62637  structure SubalgebraExpectationInput (P : SiteProfile)
 62638      (N : StarSubalgebra ℂ (TowerHilbert P →L[ℂ] TowerHilbert P)) where
 62639    E : (TowerHilbert P →L[ℂ] TowerHilbert P) → (TowerHilbert P →L[ℂ] TowerHilbert P)
 62640    into : ∀ x ∈ theFactorObject P, E x ∈ N
 62641    fixes : ∀ x ∈ N, E x=x
 62642    ortho : ∀ x ∈ theFactorObject P, ∀ b ∈ N, omegaState P (star b*(x-E x))=0
 62643  
 62644  theorem cyclic_expectation_forces_identity
 62645      (N : StarSubalgebra ℂ (TowerHilbert P →L[ℂ] TowerHilbert P))
 62646      (hNM : ∀ x ∈ N, x ∈ theFactorObject P) (F : SubalgebraExpectationInput P N)
 62647      (hcyclic : Dense ((fun x : TowerHilbert P →L[ℂ] TowerHilbert P => x (hOmega P)) '' (N : Set _)))
 62648      (x : TowerHilbert P →L[ℂ] TowerHilbert P) (hx : x ∈ theFactorObject P) : F.E x=x := by
 62649    let d := (x-F.E x) (hOmega P)
 62650    have hclosed : IsClosed {v : TowerHilbert P | inner ℂ v d=0} :=
 62651      isClosed_eq (continuous_id.inner continuous_const) continuous_const
 62652    have hsub : ((fun b : TowerHilbert P →L[ℂ] TowerHilbert P => b (hOmega P)) '' (N : Set _)) ⊆
 62653        {v : TowerHilbert P | inner ℂ v d=0} := by
 62654      rintro _ ⟨b,hb,rfl⟩
 62655      have h := F.ortho x hx b hb
 62656      rw [omega_product_inner,star_star] at h
 62657      exact h
 62658    have hz := inner_self_eq_zero.mp (closure_minimal hsub hclosed (hcyclic d))
 62659    symm
 62660    apply factor_eq_of_omega hx (hNM _ (F.into x hx))
 62661    exact sub_eq_zero.mp hz
 62662  
 62663  theorem cyclic_expectation_forces_full_algebra
 62664      (N : StarSubalgebra ℂ (TowerHilbert P →L[ℂ] TowerHilbert P))
 62665      (hNM : ∀ x ∈ N, x ∈ theFactorObject P) (F : SubalgebraExpectationInput P N)
 62666      (hcyclic : Dense ((fun x : TowerHilbert P →L[ℂ] TowerHilbert P => x (hOmega P)) '' (N : Set _))) :
 62667      ∀ x, x ∈ N ↔ x ∈ theFactorObject P := by
 62668    intro x
 62669    refine ⟨hNM x,fun hx => ?_⟩
 62670    rw [← cyclic_expectation_forces_identity N hNM F hcyclic x hx]
 62671    exact F.into x hx
 62672  
 62673  theorem proper_expected_subalgebra_not_cyclic
 62674      (N : StarSubalgebra ℂ (TowerHilbert P →L[ℂ] TowerHilbert P))
 62675      (hNM : ∀ x ∈ N, x ∈ theFactorObject P) (F : SubalgebraExpectationInput P N)
 62676      (hproper : ∃ x ∈ theFactorObject P, x ∉ N) :
 62677      ¬ Dense ((fun x : TowerHilbert P →L[ℂ] TowerHilbert P => x (hOmega P)) '' (N : Set _)) := by
 62678    intro hc
 62679    obtain ⟨x,hx,hn⟩ := hproper
 62680    exact hn ((cyclic_expectation_forces_full_algebra N hNM F hc x).mpr hx)
 62681  
 62682  #print axioms cyclic_expectation_forces_identity
 62683  #print axioms cyclic_expectation_forces_full_algebra
 62684  #print axioms proper_expected_subalgebra_not_cyclic
 62685  end
 62686  end ChatgptAudit
 62687  ''',
 62688      "TGLExt/ModularSignatureObstruction.lean":
 62689  r'''-- ---------------------------------------------------------------------
 62690  -- PEDRA DA BANCADA CHATGPT — ENTREGA_007 (05-06/09/2026), transposta em 06/09/2026
 62691  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 62692  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 62693  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 62694  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 62695  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 62696  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 62697  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 62698  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 62699  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 62700  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 62701  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 62702  -- ---------------------------------------------------------------------
 62703  import TGLExt.ConcreteFourFrame
 62704  import TGLExt.BisognanoWichmann
 62705  import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
 62706  import Mathlib.Analysis.Normed.Operator.LinearIsometry
 62707  
 62708  set_option autoImplicit false
 62709  set_option maxHeartbeats 1600000
 62710  namespace ChatgptAudit
 62711  open TGLExt Matrix
 62712  noncomputable section
 62713  
 62714  def boost4 (s : ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
 62715    !![Real.cosh s,Real.sinh s,0,0; Real.sinh s,Real.cosh s,0,0; 0,0,1,0; 0,0,0,1]
 62716  
 62717  def splitMetric4 : Matrix (Fin 4) (Fin 4) ℝ := Matrix.diagonal ![1,-1,1,-1]
 62718  
 62719  theorem boost4_preserves_eta (s : ℝ) : (boost4 s)ᵀ*eta4*boost4 s=eta4 := by
 62720    ext i j
 62721    fin_cases i <;> fin_cases j <;>
 62722      simp [boost4,eta4,Matrix.mul_apply,Matrix.transpose_apply,Fin.sum_univ_four] <;>
 62723      nlinarith [Real.cosh_sq_sub_sinh_sq s]
 62724  
 62725  theorem boost4_preserves_split (s : ℝ) : (boost4 s)ᵀ*splitMetric4*boost4 s=splitMetric4 := by
 62726    ext i j
 62727    fin_cases i <;> fin_cases j <;>
 62728      simp [boost4,splitMetric4,Matrix.mul_apply,Matrix.transpose_apply,Fin.sum_univ_four] <;>
 62729      nlinarith [Real.cosh_sq_sub_sinh_sq s]
 62730  
 62731  theorem boost4_not_euclidean {s : ℝ} (hs : s≠0) : (boost4 s)ᵀ*boost4 s ≠ 1 := by
 62732    intro h
 62733    have he := congrArg (fun A : Matrix (Fin 4) (Fin 4) ℝ => A 0 0) h
 62734    simp [boost4,Matrix.mul_apply,Matrix.transpose_apply,Fin.sum_univ_four] at he
 62735    have hz : Real.sinh s=0 := by nlinarith [Real.cosh_sq_sub_sinh_sq s,sq_nonneg (Real.sinh s)]
 62736    exact hs (Real.sinh_eq_zero.mp hz)
 62737  
 62738  theorem lorentz_solder_boost_invariant (s : ℝ) (E : Matrix (Fin 4) (Fin 4) ℝ) :
 62739      solderMetric4 (boost4 s*E)=solderMetric4 E := by
 62740    unfold solderMetric4
 62741    rw [Matrix.transpose_mul]
 62742    calc
 62743      Eᵀ*(boost4 s)ᵀ*eta4*(boost4 s*E) = Eᵀ*((boost4 s)ᵀ*eta4*boost4 s)*E := by
 62744        simp only [Matrix.mul_assoc]
 62745      _ = Eᵀ*eta4*E := by rw [boost4_preserves_eta]
 62746  
 62747  theorem euclidean_solder_not_boost_invariant {s : ℝ} (hs : s≠0)
 62748      (E : Matrix (Fin 4) (Fin 4) ℝ) (hE : IsUnit E.det) :
 62749      (boost4 s*E)ᵀ*(boost4 s*E) ≠ Eᵀ*E := by
 62750    intro h
 62751    have hu : IsUnit E := (Matrix.isUnit_iff_isUnit_det E).mpr hE
 62752    have hut : IsUnit Eᵀ := (Matrix.isUnit_iff_isUnit_det Eᵀ).mpr (by rwa [Matrix.det_transpose])
 62753    apply boost4_not_euclidean hs
 62754    apply hut.mul_left_cancel
 62755    apply hu.mul_right_cancel
 62756    simpa only [Matrix.transpose_mul,Matrix.mul_assoc,Matrix.mul_one] using h
 62757  
 62758  theorem real_gram_cannot_equal_eta (E : Matrix (Fin 4) (Fin 4) ℝ) : Eᵀ*E ≠ eta4 := by
 62759    intro h
 62760    have hd := congrArg Matrix.det h
 62761    rw [Matrix.det_mul,Matrix.det_transpose,eta4_det] at hd
 62762    nlinarith [sq_nonneg E.det]
 62763  
 62764  theorem single_boost_has_two_signatures (s : ℝ) :
 62765      ((boost4 s)ᵀ*eta4*boost4 s=eta4) ∧
 62766      ((boost4 s)ᵀ*splitMetric4*boost4 s=splitMetric4) ∧
 62767      splitMetric4 ≠ eta4 := by
 62768    refine ⟨boost4_preserves_eta s,boost4_preserves_split s,?_⟩
 62769    intro h
 62770    have he := congrArg (fun A : Matrix (Fin 4) (Fin 4) ℝ => A 2 2) h
 62771    change (1:ℝ) = -1 at he
 62772    norm_num at he
 62773  
 62774  theorem positive_norm_isometry_no_exp_eigenvector {H : Type*}
 62775      [NormedAddCommGroup H] [NormedSpace ℝ H] (U : H →ₗᵢ[ℝ] H)
 62776      {v : H} (hv : v≠0) {s : ℝ} (he : U v=Real.exp s • v) : s=0 := by
 62777    have hn := U.norm_map v
 62778    rw [he,norm_smul,Real.norm_eq_abs,abs_of_pos (Real.exp_pos s)] at hn
 62779    have hnpos := norm_pos_iff.mpr hv
 62780    have hx : Real.exp s=1 := by nlinarith
 62781    apply Real.exp_injective
 62782    simpa only [Real.exp_zero] using hx
 62783  
 62784  theorem boost4_null_expand (s : ℝ) :
 62785      (boost4 s).mulVec ![1,1,0,0] = Real.exp s • ![1,1,0,0] := by
 62786    funext i
 62787    fin_cases i <;>
 62788      simp [boost4,Matrix.mulVec,dotProduct,Fin.sum_univ_four,← Real.cosh_add_sinh]
 62789  
 62790  theorem no_injective_isometric_boost_intertwiner {H : Type*}
 62791      [NormedAddCommGroup H] [NormedSpace ℝ H] (U : H →ₗᵢ[ℝ] H)
 62792      (F : (Fin 4 → ℝ) →ₗ[ℝ] H) (hF : Function.Injective F) {s : ℝ}
 62793      (hintertwine : ∀ v, U (F v)=F ((boost4 s).mulVec v)) : s=0 := by
 62794    have hv : F ![1,1,0,0] ≠ 0 := by
 62795      intro hz
 62796      have he : (![1,1,0,0] : Fin 4 → ℝ)=0 := hF (by simpa using hz)
 62797      have h := congrFun he 0
 62798      norm_num at h
 62799    apply positive_norm_isometry_no_exp_eigenvector U hv
 62800    rw [hintertwine,boost4_null_expand,map_smul]
 62801  
 62802  theorem concrete_frame_euclidean_not_invariant {s : ℝ} (hs : s≠0) :
 62803      (boost4 s*modularFrame)ᵀ*(boost4 s*modularFrame) ≠ modularFrameᵀ*modularFrame :=
 62804    euclidean_solder_not_boost_invariant hs modularFrame modularFrame_det_isUnit
 62805  
 62806  #print axioms boost4_preserves_eta
 62807  #print axioms boost4_preserves_split
 62808  #print axioms boost4_not_euclidean
 62809  #print axioms lorentz_solder_boost_invariant
 62810  #print axioms euclidean_solder_not_boost_invariant
 62811  #print axioms real_gram_cannot_equal_eta
 62812  #print axioms single_boost_has_two_signatures
 62813  #print axioms positive_norm_isometry_no_exp_eigenvector
 62814  #print axioms boost4_null_expand
 62815  #print axioms no_injective_isometric_boost_intertwiner
 62816  #print axioms concrete_frame_euclidean_not_invariant
 62817  end
 62818  end ChatgptAudit
 62819  ''',
 62820      "TGLExt/Order007Bridges.lean":
 62821  r'''-- ---------------------------------------------------------------------
 62822  -- PEDRA DA BANCADA CHATGPT — ENTREGA_007 (05-06/09/2026), transposta em 06/09/2026
 62823  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 62824  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 62825  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 62826  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 62827  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 62828  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 62829  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 62830  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 62831  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 62832  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 62833  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 62834  -- ---------------------------------------------------------------------
 62835  import TGLExt.PeriodicCentralizerExpectation
 62836  import TGLExt.CentralizerContractBridge
 62837  import TGLExt.ModularSignatureObstruction
 62838  
 62839  set_option autoImplicit false
 62840  set_option maxHeartbeats 1200000
 62841  namespace ChatgptAudit
 62842  open TGLExt Matrix
 62843  noncomputable section
 62844  variable {P : SiteProfile}
 62845  
 62846  theorem periodic_expectation_unique (T : ℝ) (hT : 0<T) (hp : LocalPhasePeriod P T)
 62847      (F : ExpectationInput P) (x : TowerHilbert P →L[ℂ] TowerHilbert P)
 62848      (hx : x ∈ theFactorObject P) : (periodicExpectationInput P T hT hp).E x=F.E x :=
 62849    the_expectation_is_unique _ F x hx
 62850  
 62851  theorem periodic_expectation_local (T : ℝ) (hT : 0<T) (hp : LocalPhasePeriod P T)
 62852      (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 62853      (periodicExpectationInput P T hT hp).E (towerPi P a)=towerPi P (specExpect (towerW P N) a) :=
 62854    global_expectation_restricts_to_pinching _ N a
 62855  
 62856  theorem boost4_is_canonical_generator (s : ℝ) :
 62857      boost4 s = 1 + Real.sinh s • K1 + (Real.cosh s-1) • (K1*K1) := by
 62858    ext i j
 62859    fin_cases i <;> fin_cases j <;>
 62860      simp [boost4,K1]
 62861  
 62862  theorem boost4_is_canonical_block (s : ℝ) (i j : Fin 2) :
 62863      boost4 s (Fin.castLE (by decide : 2≤4) i) (Fin.castLE (by decide : 2≤4) j)=
 62864        TGLExt.boost s i j := by
 62865    fin_cases i <;> fin_cases j <;> rfl
 62866  
 62867  theorem tower_modular_cannot_intertwine_nonzero_boost (t s : ℝ)
 62868      (F : (Fin 4 → ℝ) →ₗ[ℝ] TowerHilbert P) (hF : Function.Injective F)
 62869      (hintertwine : ∀ v, modularFlow P t (F v)=F ((boost4 s).mulVec v)) : s=0 := by
 62870    let U : TowerHilbert P →ₗᵢ[ℝ] TowerHilbert P := {
 62871      toLinearMap := (modularFlowLinear P t).restrictScalars ℝ
 62872      norm_map' := modularFlow_norm t }
 62873    exact no_injective_isometric_boost_intertwiner U F hF hintertwine
 62874  
 62875  #print axioms periodic_expectation_unique
 62876  #print axioms periodic_expectation_local
 62877  #print axioms boost4_is_canonical_generator
 62878  #print axioms boost4_is_canonical_block
 62879  #print axioms tower_modular_cannot_intertwine_nonzero_boost
 62880  end
 62881  end ChatgptAudit
 62882  ''',
 62883      "TGLExt/PeriodAverageOperator.lean":
 62884  r'''-- ---------------------------------------------------------------------
 62885  -- PEDRA DA BANCADA CHATGPT — ENTREGA_007 (05-06/09/2026), transposta em 06/09/2026
 62886  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 62887  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 62888  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 62889  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 62890  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 62891  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 62892  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 62893  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 62894  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 62895  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 62896  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 62897  -- ---------------------------------------------------------------------
 62898  import TGLExt.ExpectationProjection
 62899  import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
 62900  
 62901  set_option autoImplicit false
 62902  set_option maxHeartbeats 1200000
 62903  namespace ChatgptAudit
 62904  open TGLExt MeasureTheory
 62905  noncomputable section
 62906  variable {P : SiteProfile}
 62907  
 62908  theorem modularFlow_continuous_apply (f : ℝ → TowerHilbert P) (hf : Continuous f) :
 62909      Continuous (fun t => modularFlow P t (f t)) := by
 62910    apply continuous_iff_continuousAt.mpr
 62911    intro s
 62912    rw [Metric.continuousAt_iff]
 62913    intro ε hε
 62914    obtain ⟨d,hd,hf'⟩ := Metric.continuousAt_iff.mp hf.continuousAt (ε/2) (half_pos hε)
 62915    obtain ⟨e,he,hg⟩ := Metric.continuousAt_iff.mp
 62916      (modularFlow_strongly_continuous (f s)).continuousAt (ε/2) (half_pos hε)
 62917    refine ⟨min d e,lt_min hd he,fun t ht => ?_⟩
 62918    have h1 := hf' (lt_of_lt_of_le ht (min_le_left _ _))
 62919    have h2 := hg (lt_of_lt_of_le ht (min_le_right _ _))
 62920    have h3 := dist_triangle (modularFlow P t (f t)) (modularFlow P t (f s))
 62921      (modularFlow P s (f s))
 62922    have heq : dist (modularFlow P t (f t)) (modularFlow P t (f s)) = dist (f t) (f s) :=
 62923      (modularFlowIsometry P t).isometry.dist_eq _ _
 62924    rw [heq] at h3
 62925    linarith
 62926  
 62927  theorem modular_orbit_continuous (x : TowerHilbert P →L[ℂ] TowerHilbert P)
 62928      (v : TowerHilbert P) : Continuous (fun t : ℝ => modularConjugation P t x v) := by
 62929    change Continuous (fun t => modularFlow P t (x (modularFlow P (-t) v)))
 62930    exact modularFlow_continuous_apply _
 62931      (x.continuous.comp ((modularFlow_strongly_continuous v).comp continuous_neg))
 62932  
 62933  theorem modular_orbit_bound (x : TowerHilbert P →L[ℂ] TowerHilbert P)
 62934      (v : TowerHilbert P) (t : ℝ) : ‖modularConjugation P t x v‖ ≤ ‖x‖*‖v‖ := by
 62935    change ‖modularFlow P t (x (modularFlow P (-t) v))‖ ≤ _
 62936    rw [modularFlow_norm]
 62937    simpa only [modularFlow_norm] using x.le_opNorm (modularFlow P (-t) v)
 62938  
 62939  def periodAverageVector (P : SiteProfile) (T : ℝ)
 62940      (x : TowerHilbert P →L[ℂ] TowerHilbert P) (v : TowerHilbert P) : TowerHilbert P :=
 62941    T⁻¹ • ∫ t in (0:ℝ)..T, modularConjugation P t x v
 62942  
 62943  theorem average_vector_add (T : ℝ) (x : TowerHilbert P →L[ℂ] TowerHilbert P)
 62944      (v w : TowerHilbert P) :
 62945      periodAverageVector P T x (v+w) = periodAverageVector P T x v + periodAverageVector P T x w := by
 62946    simp only [periodAverageVector,map_add]
 62947    rw [intervalIntegral.integral_add
 62948      ((modular_orbit_continuous x v).intervalIntegrable 0 T)
 62949      ((modular_orbit_continuous x w).intervalIntegrable 0 T),smul_add]
 62950  
 62951  theorem average_vector_smul (T : ℝ) (x : TowerHilbert P →L[ℂ] TowerHilbert P)
 62952      (c : ℂ) (v : TowerHilbert P) :
 62953      periodAverageVector P T x (c•v) = c•periodAverageVector P T x v := by
 62954    simp only [periodAverageVector,map_smul,intervalIntegral.integral_smul]
 62955    exact smul_comm _ _ _
 62956  
 62957  theorem average_vector_bound (T : ℝ) (hT : 0<T)
 62958      (x : TowerHilbert P →L[ℂ] TowerHilbert P) (v : TowerHilbert P) :
 62959      ‖periodAverageVector P T x v‖ ≤ ‖x‖*‖v‖ := by
 62960    have hb := intervalIntegral.norm_integral_le_of_norm_le_const
 62961      (a := (0:ℝ)) (b := T) (fun t _ => modular_orbit_bound x v t)
 62962    simp only [sub_zero,abs_of_pos hT] at hb
 62963    calc
 62964      ‖periodAverageVector P T x v‖ = T⁻¹ * ‖∫ t in (0:ℝ)..T, modularConjugation P t x v‖ := by
 62965        rw [periodAverageVector,norm_smul,Real.norm_eq_abs,abs_of_pos (inv_pos.mpr hT)]
 62966      _ ≤ T⁻¹ * (‖x‖*‖v‖*T) := mul_le_mul_of_nonneg_left hb (le_of_lt (inv_pos.mpr hT))
 62967      _ = ‖x‖*‖v‖ := by field_simp
 62968  
 62969  def periodAverage (P : SiteProfile) (T : ℝ) (hT : 0<T)
 62970      (x : TowerHilbert P →L[ℂ] TowerHilbert P) : TowerHilbert P →L[ℂ] TowerHilbert P :=
 62971    ({ toFun := periodAverageVector P T x
 62972       map_add' := average_vector_add T x
 62973       map_smul' := fun c v => average_vector_smul T x c v } :
 62974      TowerHilbert P →ₗ[ℂ] TowerHilbert P).mkContinuous ‖x‖ (average_vector_bound T hT x)
 62975  
 62976  theorem period_average_operator (T : ℝ) (hT : 0<T)
 62977      (x : TowerHilbert P →L[ℂ] TowerHilbert P) :
 62978      (∀ v, periodAverage P T hT x v = T⁻¹ • ∫ t in (0:ℝ)..T, modularConjugation P t x v) ∧
 62979        ‖periodAverage P T hT x‖ ≤ ‖x‖ := by
 62980    refine ⟨fun _ => rfl,?_⟩
 62981    exact ContinuousLinearMap.opNorm_le_bound _ (norm_nonneg _) (average_vector_bound T hT x)
 62982  
 62983  theorem period_average_commutes (T : ℝ) (hT : 0<T)
 62984      (x y : TowerHilbert P →L[ℂ] TowerHilbert P)
 62985      (hc : ∀ t, y * modularConjugation P t x = modularConjugation P t x * y) :
 62986      y * periodAverage P T hT x = periodAverage P T hT x * y := by
 62987    ext v
 62988    change y (T⁻¹ • ∫ t in (0:ℝ)..T, modularConjugation P t x v) =
 62989      T⁻¹ • ∫ t in (0:ℝ)..T, modularConjugation P t x (y v)
 62990    rw [y.map_smul_of_tower,← y.intervalIntegral_comp_comm
 62991      ((modular_orbit_continuous x v).intervalIntegrable 0 T)]
 62992    congr 1
 62993    apply intervalIntegral.integral_congr
 62994    intro t ht
 62995    exact congrArg (fun a : TowerHilbert P →L[ℂ] TowerHilbert P => a v) (hc t)
 62996  
 62997  theorem period_average_mem_factor (T : ℝ) (hT : 0<T)
 62998      (x : TowerHilbert P →L[ℂ] TowerHilbert P) (hx : x ∈ theFactorObject P) :
 62999      periodAverage P T hT x ∈ theFactorObject P := by
 63000    change periodAverage P T hT x ∈ StarSubalgebra.centralizer ℂ
 63001      ((StarSubalgebra.centralizer ℂ (towerImage P) :
 63002        StarSubalgebra ℂ (TowerHilbert P →L[ℂ] TowerHilbert P)) : Set _)
 63003    rw [StarSubalgebra.mem_centralizer_iff]
 63004    intro y hy
 63005    have hsig (t : ℝ) := (modularConjugation_preserves_factor P t x).mp hx
 63006    have hc (t : ℝ) : y * modularConjugation P t x = modularConjugation P t x * y ∧
 63007        star y * modularConjugation P t x = modularConjugation P t x * star y := by
 63008      have hh := hsig t
 63009      change modularConjugation P t x ∈ StarSubalgebra.centralizer ℂ
 63010        ((StarSubalgebra.centralizer ℂ (towerImage P) :
 63011          StarSubalgebra ℂ (TowerHilbert P →L[ℂ] TowerHilbert P)) : Set _) at hh
 63012      rw [StarSubalgebra.mem_centralizer_iff] at hh
 63013      exact hh y hy
 63014    exact ⟨period_average_commutes T hT x y (fun t => (hc t).1),
 63015      period_average_commutes T hT x (star y) (fun t => (hc t).2)⟩
 63016  
 63017  #print axioms modularFlow_continuous_apply
 63018  #print axioms modular_orbit_continuous
 63019  #print axioms modular_orbit_bound
 63020  #print axioms periodAverageVector
 63021  #print axioms average_vector_add
 63022  #print axioms average_vector_smul
 63023  #print axioms average_vector_bound
 63024  #print axioms periodAverage
 63025  #print axioms period_average_operator
 63026  #print axioms period_average_commutes
 63027  #print axioms period_average_mem_factor
 63028  end
 63029  end ChatgptAudit
 63030  ''',
 63031      "TGLExt/PeriodAveragePrefix.lean":
 63032  r'''-- ---------------------------------------------------------------------
 63033  -- PEDRA DA BANCADA CHATGPT — ENTREGA_007 (05-06/09/2026), transposta em 06/09/2026
 63034  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 63035  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 63036  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 63037  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 63038  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 63039  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 63040  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 63041  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 63042  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 63043  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 63044  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 63045  -- ---------------------------------------------------------------------
 63046  import TGLExt.PeriodAverageOperator
 63047  import TGLExt.StationaryModularPeriod
 63048  import TGLExt.LocalCentralizerExpectation
 63049  import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
 63050  
 63051  set_option autoImplicit false
 63052  set_option maxHeartbeats 1200000
 63053  namespace ChatgptAudit
 63054  open TGLExt Matrix MeasureTheory
 63055  noncomputable section
 63056  variable {P : SiteProfile}
 63057  
 63058  def LocalPhasePeriod (P : SiteProfile) (T : ℝ) : Prop :=
 63059    ∀ N (i j : chainIdx N),
 63060      modularPhase T (Real.log (towerW P N i)-Real.log (towerW P N j)) = 1
 63061  
 63062  theorem lattice_local_phase_period {r : ℝ} (hr : r ≠ 0) (h : SiteLogLattice P r) :
 63063      LocalPhasePeriod P (2*Real.pi/|r|) := by
 63064    intro N i j
 63065    obtain ⟨k,hk⟩ := tower_log_lattice h N i j
 63066    rw [hk,modularPhase_lattice_period hr]
 63067  
 63068  theorem integral_modularPhase (T r : ℝ) (hp : modularPhase T r = 1) :
 63069      (∫ t in (0:ℝ)..T, modularPhase t r) = if r=0 then (T:ℂ) else 0 := by
 63070    by_cases hr : r=0
 63071    · subst r
 63072      simp [modularPhase]
 63073    · rw [if_neg hr]
 63074      have hc : (r:ℂ)*Complex.I ≠ 0 := mul_ne_zero (by exact_mod_cast hr) Complex.I_ne_zero
 63075      have he (t : ℝ) : modularPhase t r = Complex.exp (((r:ℂ)*Complex.I)*t) := by
 63076        unfold modularPhase
 63077        congr 1
 63078        push_cast
 63079        ring
 63080      simp_rw [he]
 63081      rw [integral_exp_mul_complex hc,← he T]
 63082      simp [hp]
 63083  
 63084  def matrixEntryCLM (N : ℕ) (i j : chainIdx N) :
 63085      Matrix (chainIdx N) (chainIdx N) ℂ →L[ℂ] ℂ :=
 63086    (ContinuousLinearMap.proj j : (chainIdx N → ℂ) →L[ℂ] ℂ).comp
 63087      (ContinuousLinearMap.proj i : (chainIdx N → chainIdx N → ℂ) →L[ℂ] (chainIdx N → ℂ))
 63088  
 63089  theorem integral_flowLevel (T : ℝ) (hp : LocalPhasePeriod P T) (N : ℕ)
 63090      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 63091      (∫ t in (0:ℝ)..T, flowLevel P t N a) = T • specExpect (towerW P N) a := by
 63092    ext i j
 63093    have hi := (matrixEntryCLM N i j).intervalIntegral_comp_comm (μ := volume)
 63094      ((flowLevel_continuous (P := P) N a).intervalIntegrable 0 T)
 63095    change (∫ t in (0:ℝ)..T, flowLevel P t N a i j) =
 63096      (∫ t in (0:ℝ)..T, flowLevel P t N a) i j at hi
 63097    rw [← hi]
 63098    simp only [flowLevel,intervalIntegral.integral_mul_const,integral_modularPhase T _ (hp N i j)]
 63099    have he : Real.log (towerW P N i)-Real.log (towerW P N j)=0 ↔ towerW P N i=towerW P N j := by
 63100      rw [sub_eq_zero]
 63101      exact ⟨Real.log_injOn_pos (towerW_pos P N i) (towerW_pos P N j),congrArg Real.log⟩
 63102    by_cases hij : towerW P N i=towerW P N j
 63103    · simp [hij,specExpect]
 63104    · simp [he,hij,specExpect]
 63105  
 63106  def levelEmbeddingCLM (P : SiteProfile) (N : ℕ) :
 63107      Matrix (chainIdx N) (chainIdx N) ℂ →L[ℂ] TowerHilbert P :=
 63108    { toLinearMap := levelEmbedding P N
 63109      cont := (levelEmbedding P N).continuous_of_finiteDimensional }
 63110  
 63111  theorem integral_modularFlow_local (T : ℝ) (hp : LocalPhasePeriod P T) (N : ℕ)
 63112      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 63113      (∫ t in (0:ℝ)..T, modularFlow P t (levelEmbedding P N a)) =
 63114        T • levelEmbedding P N (specExpect (towerW P N) a) := by
 63115    have h (t : ℝ) : modularFlow P t (levelEmbedding P N a) =
 63116        levelEmbeddingCLM P N (flowLevel P t N a) := by
 63117      change modularFlow P t ((tof P N a : TowerPre P) : TowerHilbert P) = _
 63118      rw [modularFlow_coe,flowPre_tof]
 63119      rfl
 63120    simp_rw [h]
 63121    rw [(levelEmbeddingCLM P N).intervalIntegral_comp_comm
 63122      ((flowLevel_continuous (P := P) N a).intervalIntegrable 0 T),integral_flowLevel T hp,
 63123      (levelEmbeddingCLM P N).map_smul_of_tower]
 63124    rfl
 63125  
 63126  theorem period_average_prefix (T : ℝ) (hT : 0<T) (hp : LocalPhasePeriod P T)
 63127      (N : ℕ) (x : TowerHilbert P →L[ℂ] TowerHilbert P) :
 63128      towerExpectation P N (periodAverage P T hT x) =
 63129        towerPi P (specExpect (towerW P N) (expectationMatrix P N x)) := by
 63130    apply factor_eq_of_omega (expectation_mem_factor _ _) (towerPi_mem_factor _)
 63131    rw [expectation_omega,towerPi_omega,(period_average_operator T hT x).1]
 63132    have ho (t : ℝ) : modularConjugation P t x (hOmega P) = modularFlow P t (x (hOmega P)) := by
 63133      change modularFlow P t (x (modularFlow P (-t) (hOmega P))) = _
 63134      rw [modularFlow_fixes_omega]
 63135    simp_rw [ho]
 63136    rw [(levelProject P N).map_smul_of_tower,← (levelProject P N).intervalIntegral_comp_comm
 63137      ((modularFlow_strongly_continuous (x (hOmega P))).intervalIntegrable 0 T)]
 63138    simp_rw [project_flow_commutes,← expectation_omega]
 63139    change T⁻¹ • (∫ t in (0:ℝ)..T,
 63140      modularFlow P t (towerPi P (expectationMatrix P N x) (hOmega P))) = _
 63141    simp_rw [towerPi_omega]
 63142    change T⁻¹ • (∫ t in (0:ℝ)..T,
 63143      modularFlow P t (levelEmbedding P N (expectationMatrix P N x))) =
 63144      levelEmbedding P N (specExpect (towerW P N) (expectationMatrix P N x))
 63145    rw [integral_modularFlow_local T hp,smul_smul,inv_mul_cancel₀ (ne_of_gt hT),one_smul]
 63146  
 63147  #print axioms lattice_local_phase_period
 63148  #print axioms integral_modularPhase
 63149  #print axioms integral_flowLevel
 63150  #print axioms integral_modularFlow_local
 63151  #print axioms period_average_prefix
 63152  end
 63153  end ChatgptAudit
 63154  ''',
 63155      "TGLExt/PeriodicBorchersObstruction.lean":
 63156  r'''-- ---------------------------------------------------------------------
 63157  -- PEDRA DA BANCADA CHATGPT — ENTREGA_007 (05-06/09/2026), transposta em 06/09/2026
 63158  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 63159  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 63160  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 63161  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 63162  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 63163  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 63164  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 63165  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 63166  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 63167  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 63168  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 63169  -- ---------------------------------------------------------------------
 63170  import TGLExt.StationaryModularPeriod
 63171  import Mathlib.Analysis.SpecificLimits.Basic
 63172  
 63173  set_option autoImplicit false
 63174  namespace ChatgptAudit
 63175  open TGLExt Filter Topology
 63176  noncomputable section
 63177  variable {P : SiteProfile}
 63178  
 63179  theorem contraction_invariant_continuous_constant {X : Type*} [TopologicalSpace X] [T2Space X]
 63180      (f : ℝ → X) (hf : ContinuousAt f 0) {c : ℝ} (hc0 : 0≤c) (hc1 : c<1)
 63181      (hinv : ∀ a, f (c*a)=f a) (a : ℝ) : f a=f 0 := by
 63182    have hi (n : ℕ) : f (c^n*a)=f a := by
 63183      induction n with
 63184      | zero => simp
 63185      | succ n ih => rw [pow_succ',mul_assoc,hinv,ih]
 63186    have ht : Tendsto (fun n : ℕ => c^n*a) atTop (𝓝 0) := by
 63187      simpa only [zero_mul] using (tendsto_pow_atTop_nhds_zero_of_lt_one hc0 hc1).mul_const a
 63188    have hl := hf.tendsto.comp ht
 63189    simp only [Function.comp_def,hi] at hl
 63190    exact tendsto_nhds_unique tendsto_const_nhds hl
 63191  
 63192  theorem periodic_borchers_trivial (T : ℝ) (hT : 0<T)
 63193      (hperiod : modularFlow P T=id)
 63194      (V : ℝ → (TowerHilbert P →L[ℂ] TowerHilbert P))
 63195      (hcont : ∀ v, ContinuousAt (fun a => V a v) 0) (hzero : V 0=1)
 63196      (hborchers : ∀ t a, modularConjugation P t (V a)=V (Real.exp (-2*Real.pi*t)*a)) :
 63197      ∀ a, V a=1 := by
 63198    have hU (v : TowerHilbert P) : modularFlow P T v=v := congrFun hperiod v
 63199    have hm (v : TowerHilbert P) : modularFlow P (-T) v=v := by
 63200      have h := modularFlow_inverse (P := P) T v
 63201      rwa [hU] at h
 63202    have hconj (x : TowerHilbert P →L[ℂ] TowerHilbert P) : modularConjugation P T x=x := by
 63203      ext v
 63204      change modularFlow P T (x (modularFlow P (-T) v))=x v
 63205      rw [hU,hm]
 63206    have hi (a : ℝ) : V (Real.exp (-2*Real.pi*T)*a)=V a := by
 63207      rw [← hborchers T a,hconj]
 63208    have hc : Real.exp (-2*Real.pi*T)<1 := Real.exp_lt_one_iff.mpr (by nlinarith [Real.pi_pos])
 63209    intro a
 63210    ext v
 63211    have h := contraction_invariant_continuous_constant (fun a => V a v) (hcont v)
 63212      (le_of_lt (Real.exp_pos _)) hc (fun b => congrArg (fun A => A v) (hi b)) a
 63213    simpa only [hzero,one_apply_eq_self] using h
 63214  
 63215  #print axioms contraction_invariant_continuous_constant
 63216  #print axioms periodic_borchers_trivial
 63217  end
 63218  end ChatgptAudit
 63219  ''',
 63220      "TGLExt/PeriodicCentralizerExpectation.lean":
 63221  r'''-- ---------------------------------------------------------------------
 63222  -- PEDRA DA BANCADA CHATGPT — ENTREGA_007 (05-06/09/2026), transposta em 06/09/2026
 63223  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 63224  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 63225  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 63226  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 63227  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 63228  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 63229  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 63230  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 63231  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 63232  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 63233  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 63234  -- ---------------------------------------------------------------------
 63235  import TGLExt.PeriodAveragePrefix
 63236  import TGLExt.TracialCentralizerExpectation
 63237  
 63238  set_option autoImplicit false
 63239  set_option maxHeartbeats 1200000
 63240  namespace ChatgptAudit
 63241  open TGLExt Filter Topology
 63242  noncomputable section
 63243  variable {P : SiteProfile}
 63244  
 63245  theorem period_average_into (T : ℝ) (hT : 0<T) (hp : LocalPhasePeriod P T)
 63246      (x : TowerHilbert P →L[ℂ] TowerHilbert P) (hx : x ∈ theFactorObject P) :
 63247      periodAverage P T hT x ∈ omegaCentralizer P := by
 63248    apply centralizer_from_expectations _ (period_average_mem_factor T hT x hx)
 63249    intro N
 63250    rw [period_average_prefix T hT hp]
 63251    exact pinching_into_global_centralizer _ _
 63252  
 63253  theorem period_average_fixes (T : ℝ) (hT : 0<T) (hp : LocalPhasePeriod P T)
 63254      (x : TowerHilbert P →L[ℂ] TowerHilbert P) (hx : x ∈ omegaCentralizer P) :
 63255      periodAverage P T hT x = x := by
 63256    have he (N : ℕ) : towerExpectation P N (periodAverage P T hT x) = towerExpectation P N x := by
 63257      rw [period_average_prefix T hT hp,
 63258        pinching_fixes_global_local N _ (expectation_of_centralizer_is_centralizer N x hx)]
 63259      rfl
 63260    apply factor_eq_of_omega (period_average_mem_factor T hT x hx.1) hx.1
 63261    have ht := expectation_omega_limit (periodAverage P T hT x)
 63262    simp only [he] at ht
 63263    exact tendsto_nhds_unique ht (expectation_omega_limit x)
 63264  
 63265  theorem period_average_ortho (T : ℝ) (hT : 0<T) (hp : LocalPhasePeriod P T)
 63266      (x b : TowerHilbert P →L[ℂ] TowerHilbert P) (hb : b ∈ omegaCentralizer P) :
 63267      omegaState P (star b*(x-periodAverage P T hT x)) = 0 := by
 63268    have hn (N : ℕ) : inner ℂ (towerExpectation P N b (hOmega P))
 63269        (towerExpectation P N x (hOmega P)-towerExpectation P N (periodAverage P T hT x) (hOmega P)) = 0 := by
 63270      have h := pinching_global_ortho N (expectationMatrix P N x) (towerExpectation P N b)
 63271        (expectation_of_centralizer_is_centralizer N b hb)
 63272      rw [omega_product_inner,star_star] at h
 63273      rw [period_average_prefix T hT hp]
 63274      exact h
 63275    have ht : Tendsto (fun N => inner ℂ (towerExpectation P N b (hOmega P))
 63276        (towerExpectation P N x (hOmega P)-towerExpectation P N (periodAverage P T hT x) (hOmega P)))
 63277        atTop (𝓝 (inner ℂ (b (hOmega P)) (x (hOmega P)-periodAverage P T hT x (hOmega P)))) :=
 63278      (expectation_omega_limit b).inner
 63279        ((expectation_omega_limit x).sub (expectation_omega_limit (periodAverage P T hT x)))
 63280    have he : (fun N => inner ℂ (towerExpectation P N b (hOmega P))
 63281      (towerExpectation P N x (hOmega P)-towerExpectation P N (periodAverage P T hT x) (hOmega P))) =
 63282      (fun _ : ℕ => (0:ℂ)) := funext hn
 63283    rw [he] at ht
 63284    have hz := tendsto_nhds_unique ht tendsto_const_nhds
 63285    rw [omega_product_inner,star_star]
 63286    exact hz
 63287  
 63288  def periodicExpectationInput (P : SiteProfile) (T : ℝ) (hT : 0<T)
 63289      (hp : LocalPhasePeriod P T) : ExpectationInput P where
 63290    E := periodAverage P T hT
 63291    into := period_average_into T hT hp
 63292    fixes := period_average_fixes T hT hp
 63293    ortho := fun x _ b hb => period_average_ortho T hT hp x b hb
 63294  
 63295  def stationaryExpectationInput (P : SiteProfile) (p : ℝ) (hp : ∀ n, P.w n=p)
 63296      (hne : p ≠ 1/2) : ExpectationInput P :=
 63297    periodicExpectationInput P (2*Real.pi/|Real.log p-Real.log (1-p)|)
 63298      (div_pos (mul_pos (by norm_num) Real.pi_pos)
 63299        (abs_pos.mpr (stationary_log_gap_ne_zero hp hne)))
 63300      (lattice_local_phase_period (stationary_log_gap_ne_zero hp hne) (stationary_site_log_lattice hp))
 63301  
 63302  theorem half_profile_has_period (hp : ∀ n, P.w n=1/2) (T : ℝ) : LocalPhasePeriod P T := by
 63303    intro N i j
 63304    rw [half_profile_weights hp N i j,sub_self]
 63305    simp [modularPhase]
 63306  
 63307  theorem periodic_half_agrees (hp : ∀ n, P.w n=1/2) (T : ℝ) (hT : 0<T)
 63308      (x : TowerHilbert P →L[ℂ] TowerHilbert P) (hx : x ∈ theFactorObject P) :
 63309      (periodicExpectationInput P T hT (half_profile_has_period hp T)).E x =
 63310        (tracialExpectationInput P hp).E x := by
 63311    exact period_average_fixes T hT (half_profile_has_period hp T) x
 63312      ((half_profile_centralizer_is_factor hp x).mpr hx)
 63313  
 63314  #print axioms period_average_into
 63315  #print axioms period_average_fixes
 63316  #print axioms period_average_ortho
 63317  #print axioms periodicExpectationInput
 63318  #print axioms stationaryExpectationInput
 63319  #print axioms half_profile_has_period
 63320  #print axioms periodic_half_agrees
 63321  end
 63322  end ChatgptAudit
 63323  ''',
 63324      "TGLExt/ProductBorchersObstruction.lean":
 63325  r'''-- ---------------------------------------------------------------------
 63326  -- PEDRA DA BANCADA CHATGPT — ENTREGA_007 (05-06/09/2026), transposta em 06/09/2026
 63327  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 63328  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 63329  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 63330  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 63331  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 63332  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 63333  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 63334  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 63335  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 63336  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 63337  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 63338  -- ---------------------------------------------------------------------
 63339  import TGLExt.PeriodicBorchersObstruction
 63340  import TGLExt.ModularFlowSpectrum
 63341  import TGLExt.ExpectationProjection
 63342  
 63343  set_option autoImplicit false
 63344  set_option maxHeartbeats 1200000
 63345  namespace ChatgptAudit
 63346  open TGLExt Filter Topology
 63347  noncomputable section
 63348  variable {P : SiteProfile}
 63349  
 63350  theorem eigenvector_diagonal_modular_invariant (t : ℝ)
 63351      (x : TowerHilbert P →L[ℂ] TowerHilbert P) (N : ℕ) (i j : chainIdx N) :
 63352      inner ℂ (localEigenvector P N i j) (modularConjugation P t x (localEigenvector P N i j)) =
 63353        inner ℂ (localEigenvector P N i j) (x (localEigenvector P N i j)) := by
 63354    change inner ℂ (localEigenvector P N i j)
 63355      (modularFlow P t (x (modularFlow P (-t) (localEigenvector P N i j)))) = _
 63356    rw [flow_inner_transport,modularFlow_eigenvector,map_smul,inner_smul_left,inner_smul_right,
 63357      ← mul_assoc,Complex.conj_mul',modularPhase_norm,Complex.ofReal_one,one_pow,one_mul]
 63358  
 63359  theorem isometry_fixed_of_diagonal
 63360      (V : TowerHilbert P →L[ℂ] TowerHilbert P) (v : TowerHilbert P)
 63361      (hn : ‖V v‖=‖v‖) (hi : inner ℂ v (V v)=inner ℂ v v) : V v=v := by
 63362    have he := norm_sub_sq (𝕜 := ℂ) v (V v)
 63363    rw [hn,hi,← norm_sq_eq_re_inner (𝕜 := ℂ)] at he
 63364    have hz : ‖v-V v‖=0 := by nlinarith [norm_nonneg (v-V v)]
 63365    exact (sub_eq_zero.mp (norm_eq_zero.mp hz)).symm
 63366  
 63367  theorem product_borchers_fixes_eigenvector
 63368      (V : ℝ → (TowerHilbert P →L[ℂ] TowerHilbert P))
 63369      (hcont : ∀ v, ContinuousAt (fun a => V a v) 0) (hzero : V 0=1)
 63370      (hnorm : ∀ a v, ‖V a v‖=‖v‖)
 63371      (hborchers : ∀ t a, modularConjugation P t (V a)=V (Real.exp (-2*Real.pi*t)*a))
 63372      (a : ℝ) (N : ℕ) (i j : chainIdx N) :
 63373      V a (localEigenvector P N i j)=localEigenvector P N i j := by
 63374    let v := localEigenvector P N i j
 63375    have hf : ContinuousAt (fun a => inner ℂ v (V a v)) 0 := continuousAt_const.inner (hcont v)
 63376    have hinv (b : ℝ) : inner ℂ v (V (Real.exp (-2*Real.pi)*b) v)=inner ℂ v (V b v) := by
 63377      have h := eigenvector_diagonal_modular_invariant (P := P) 1 (V b) N i j
 63378      rw [hborchers,mul_one] at h
 63379      exact h
 63380    have hc : Real.exp (-2*Real.pi)<1 := Real.exp_lt_one_iff.mpr (by nlinarith [Real.pi_pos])
 63381    have hh := contraction_invariant_continuous_constant (fun a => inner ℂ v (V a v)) hf
 63382      (le_of_lt (Real.exp_pos _)) hc hinv a
 63383    rw [hzero,one_apply_eq_self] at hh
 63384    exact isometry_fixed_of_diagonal (V a) v (hnorm a v) hh
 63385  
 63386  theorem product_borchers_trivial
 63387      (V : ℝ → (TowerHilbert P →L[ℂ] TowerHilbert P))
 63388      (hcont : ∀ v, ContinuousAt (fun a => V a v) 0) (hzero : V 0=1)
 63389      (hnorm : ∀ a v, ‖V a v‖=‖v‖)
 63390      (hborchers : ∀ t a, modularConjugation P t (V a)=V (Real.exp (-2*Real.pi*t)*a)) :
 63391      ∀ a, V a=1 := by
 63392    intro a
 63393    have hspan : ∀ v ∈ Submodule.span ℂ (localEigenvectors P), V a v=v := by
 63394      intro v hv
 63395      induction hv using Submodule.span_induction with
 63396      | mem v hv =>
 63397        obtain ⟨N,i,j,rfl⟩ := hv
 63398        exact product_borchers_fixes_eigenvector V hcont hzero hnorm hborchers a N i j
 63399      | zero => exact map_zero _
 63400      | add v w hv hw he hf => rw [map_add,he,hf]
 63401      | smul c v hv he => rw [map_smul,he]
 63402    ext v
 63403    exact closure_minimal hspan (isClosed_eq (V a).continuous continuous_id)
 63404      (localEigenvectors_total (P := P) v)
 63405  
 63406  #print axioms eigenvector_diagonal_modular_invariant
 63407  #print axioms isometry_fixed_of_diagonal
 63408  #print axioms product_borchers_fixes_eigenvector
 63409  #print axioms product_borchers_trivial
 63410  end
 63411  end ChatgptAudit
 63412  ''',
 63413      "TGLExt/StationaryModularPeriod.lean":
 63414  r'''-- ---------------------------------------------------------------------
 63415  -- PEDRA DA BANCADA CHATGPT — ENTREGA_007 (05-06/09/2026), transposta em 06/09/2026
 63416  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 63417  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 63418  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 63419  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 63420  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 63421  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 63422  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 63423  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 63424  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 63425  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 63426  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 63427  -- ---------------------------------------------------------------------
 63428  import TGLExt.ModularFlowAlgebra
 63429  import Mathlib.Analysis.SpecialFunctions.Complex.Log
 63430  
 63431  set_option autoImplicit false
 63432  set_option maxHeartbeats 1200000
 63433  namespace ChatgptAudit
 63434  open TGLExt Matrix UniformSpace
 63435  noncomputable section
 63436  variable {P : SiteProfile}
 63437  
 63438  def SiteLogLattice (P : SiteProfile) (r : ℝ) : Prop :=
 63439    ∀ n (i j : Fin 2), ∃ k : ℤ,
 63440      Real.log (siteW (P.w n) i) - Real.log (siteW (P.w n) j) = k * r
 63441  
 63442  theorem tower_log_lattice {r : ℝ} (h : SiteLogLattice P r) (N : ℕ)
 63443      (i j : chainIdx N) : ∃ k : ℤ,
 63444      Real.log (towerW P N i) - Real.log (towerW P N j) = k * r := by
 63445    induction N with
 63446    | zero => exact h 0 i j
 63447    | succ n ih =>
 63448      rcases i with ⟨i,u⟩
 63449      rcases j with ⟨j,v⟩
 63450      obtain ⟨k,hk⟩ := ih i j
 63451      obtain ⟨l,hl⟩ := h (n+1) u v
 63452      refine ⟨k+l,?_⟩
 63453      simp only [towerW,Real.log_mul (ne_of_gt (towerW_pos P n i))
 63454        (ne_of_gt (siteW_pos (P.pos _) (P.lt_one _) u)),
 63455        Real.log_mul (ne_of_gt (towerW_pos P n j))
 63456        (ne_of_gt (siteW_pos (P.pos _) (P.lt_one _) v)),Int.cast_add]
 63457      linarith
 63458  
 63459  theorem modularPhase_lattice_period {r : ℝ} (hr : r ≠ 0) (k : ℤ) :
 63460      modularPhase (2*Real.pi/|r|) (k*r) = 1 := by
 63461    unfold modularPhase
 63462    have hrC : (r : ℂ) ≠ 0 := by exact_mod_cast hr
 63463    apply Complex.exp_eq_one_iff.mpr
 63464    rcases lt_or_gt_of_ne hr with hn | hp
 63465    · refine ⟨-k,?_⟩
 63466      rw [abs_of_neg hn]
 63467      push_cast
 63468      field_simp [hrC]
 63469    · refine ⟨k,?_⟩
 63470      rw [abs_of_pos hp]
 63471      push_cast
 63472      field_simp [hrC]
 63473  
 63474  theorem lattice_flowLevel_period {r : ℝ} (hr : r ≠ 0) (h : SiteLogLattice P r)
 63475      (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 63476      flowLevel P (2*Real.pi/|r|) N a = a := by
 63477    ext i j
 63478    obtain ⟨k,hk⟩ := tower_log_lattice h N i j
 63479    simp only [flowLevel,hk,modularPhase_lattice_period hr,one_mul]
 63480  
 63481  theorem lattice_modular_period {r : ℝ} (hr : r ≠ 0) (h : SiteLogLattice P r) :
 63482      modularFlow P (2*Real.pi/|r|) = id := by
 63483    funext x
 63484    refine Completion.induction_on x (isClosed_eq
 63485      (modularFlow_continuous _) continuous_id) ?_
 63486    intro v
 63487    obtain ⟨N,a,rfl⟩ := exists_tof v
 63488    rw [modularFlow_coe,flowPre_tof,lattice_flowLevel_period hr h]
 63489    rfl
 63490  
 63491  theorem stationary_site_log_lattice {p : ℝ} (hp : ∀ n, P.w n = p) :
 63492      SiteLogLattice P (Real.log p - Real.log (1-p)) := by
 63493    intro n i j
 63494    fin_cases i <;> fin_cases j
 63495    · exact ⟨0,by simp [siteW,hp]⟩
 63496    · exact ⟨1,by simp [siteW,hp]⟩
 63497    · exact ⟨-1,by simp [siteW,hp]⟩
 63498    · exact ⟨0,by simp [siteW,hp]⟩
 63499  
 63500  theorem stationary_log_gap_ne_zero {p : ℝ} (hp : ∀ n, P.w n = p) (hne : p ≠ 1/2) :
 63501      Real.log p - Real.log (1-p) ≠ 0 := by
 63502    have hpos : 0 < p := by rw [← hp 0]; exact P.pos 0
 63503    have hlt : p < 1 := by rw [← hp 0]; exact P.lt_one 0
 63504    intro h
 63505    have he := Real.log_injOn_pos hpos (show 0 < 1-p by linarith) (sub_eq_zero.mp h)
 63506    apply hne
 63507    linarith
 63508  
 63509  theorem stationary_modular_period {p : ℝ} (hp : ∀ n, P.w n = p) (hne : p ≠ 1/2) :
 63510      modularFlow P (2*Real.pi/|Real.log (p/(1-p))|) = id := by
 63511    have hpos : 0 < p := by rw [← hp 0]; exact P.pos 0
 63512    have hlt : p < 1 := by rw [← hp 0]; exact P.lt_one 0
 63513    rw [Real.log_div (ne_of_gt hpos) (ne_of_gt (show 0 < 1-p by linarith))]
 63514    exact lattice_modular_period (stationary_log_gap_ne_zero hp hne) (stationary_site_log_lattice hp)
 63515  
 63516  #print axioms tower_log_lattice
 63517  #print axioms modularPhase_lattice_period
 63518  #print axioms lattice_flowLevel_period
 63519  #print axioms lattice_modular_period
 63520  #print axioms stationary_site_log_lattice
 63521  #print axioms stationary_log_gap_ne_zero
 63522  #print axioms stationary_modular_period
 63523  end
 63524  end ChatgptAudit
 63525  ''',
 63526      "TGLExt/TailNotCyclic.lean":
 63527  r'''-- ---------------------------------------------------------------------
 63528  -- PEDRA DA BANCADA CHATGPT — ENTREGA_007 (05-06/09/2026), transposta em 06/09/2026
 63529  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 63530  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 63531  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 63532  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 63533  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 63534  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 63535  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 63536  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 63537  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 63538  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 63539  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 63540  -- ---------------------------------------------------------------------
 63541  import TGLExt.ChainTailClosure
 63542  import TGLExt.ChainVolumePositive
 63543  import TGLExt.TracialCentralizerExpectation
 63544  
 63545  set_option autoImplicit false
 63546  set_option maxHeartbeats 1200000
 63547  namespace ChatgptAudit
 63548  open TGLExt Matrix
 63549  noncomputable section
 63550  variable {P : SiteProfile}
 63551  
 63552  theorem tail_prefix_expectation_scalar (N : ℕ)
 63553      (x : TowerHilbert P →L[ℂ] TowerHilbert P) (hx : x ∈ chainTailClosure P (N+1)) :
 63554      towerExpectation P N x = omegaState P x • (1 : TowerHilbert P →L[ℂ] TowerHilbert P) := by
 63555    have hc : ∀ a : Matrix (chainIdx N) (chainIdx N) ℂ, towerPi P a*x=x*towerPi P a := by
 63556      intro a
 63557      have hh := hx
 63558      change x ∈ StarSubalgebra.centralizer ℂ
 63559        ((StarSubalgebra.centralizer ℂ (chainLocalAlgebra P (Set.Ici (N+1)) : Set _) :
 63560          StarSubalgebra ℂ (TowerHilbert P →L[ℂ] TowerHilbert P)) : Set _) at hh
 63561      rw [StarSubalgebra.mem_centralizer_iff] at hh
 63562      exact (hh _ (prefix_mem_tail_commutant N a)).1
 63563    obtain ⟨c,he⟩ := expectation_central_scalar N x (chain_tail_mem_factor _ hx) hc
 63564    have hw := expectation_preserves_state N x
 63565    rw [he,omega_scalar] at hw
 63566    simpa only [hw] using he
 63567  
 63568  theorem tail_mark_factorization (x : TowerHilbert P →L[ℂ] TowerHilbert P)
 63569      (hx : x ∈ chainTailClosure P 1) :
 63570      omegaState P (siteMark P 0*x) = (P.w 0:ℂ)*omegaState P x := by
 63571    have he := expectation_bimodular 0 (Matrix.single (0:Fin 2) 0 (1:ℂ)) 1 x
 63572      (chain_tail_mem_factor _ hx)
 63573    simp only [towerPi_one,mul_one] at he
 63574    change towerExpectation P 0 (siteMark P 0*x) = siteMark P 0*towerExpectation P 0 x at he
 63575    rw [← expectation_preserves_state 0 (siteMark P 0*x),he,tail_prefix_expectation_scalar 0 x hx,
 63576      mul_smul_comm,mul_one]
 63577    change inner ℂ (hOmega P) (omegaState P x • siteMark P 0 (hOmega P)) = _
 63578    rw [inner_smul_right]
 63579    change omegaState P x * omegaState P (siteMark P 0) = _
 63580    rw [siteMark_state,mul_comm]
 63581  
 63582  def tailWitness (P : SiteProfile) : TowerHilbert P :=
 63583    siteMark P 0 (hOmega P) - (P.w 0:ℂ) • hOmega P
 63584  
 63585  theorem tail_witness_orthogonal (x : TowerHilbert P →L[ℂ] TowerHilbert P)
 63586      (hx : x ∈ chainTailClosure P 1) : inner ℂ (tailWitness P) (x (hOmega P)) = 0 := by
 63587    have he : inner ℂ (siteMark P 0 (hOmega P)) (x (hOmega P)) = omegaState P (siteMark P 0*x) := by
 63588      rw [omega_product_inner,siteMark_star]
 63589    rw [tailWitness,inner_sub_left,inner_smul_left,he]
 63590    simp only [Complex.conj_ofReal]
 63591    change omegaState P (siteMark P 0*x) - (P.w 0:ℂ)*omegaState P x = 0
 63592    rw [tail_mark_factorization x hx,sub_self]
 63593  
 63594  theorem tail_witness_inner : inner ℂ (tailWitness P) (tailWitness P) = (P.w 0*(1-P.w 0):ℝ) := by
 63595    have hee : inner ℂ (siteMark P 0 (hOmega P)) (siteMark P 0 (hOmega P)) = (P.w 0:ℂ) := by
 63596      have h := omega_product_inner (P := P) (siteMark P 0) (siteMark P 0)
 63597      rw [siteMark_square,siteMark_star,siteMark_state] at h
 63598      exact h.symm
 63599    have heo : inner ℂ (siteMark P 0 (hOmega P)) (hOmega P) = (P.w 0:ℂ) := by
 63600      have h := omega_product_inner (P := P) (siteMark P 0) 1
 63601      simp only [mul_one,siteMark_star,one_apply_eq_self] at h
 63602      rw [← h,siteMark_state]
 63603    have hoe : inner ℂ (hOmega P) (siteMark P 0 (hOmega P)) = (P.w 0:ℂ) := siteMark_state 0
 63604    simp only [tailWitness,inner_sub_left,inner_sub_right,inner_smul_left,inner_smul_right,
 63605      Complex.conj_ofReal,hee,heo,hoe,hOmega_inner_self]
 63606    push_cast
 63607    ring
 63608  
 63609  theorem tail_witness_norm_sq : ‖tailWitness P‖^2 = P.w 0*(1-P.w 0) := by
 63610    rw [norm_sq_eq_re_inner (𝕜 := ℂ),tail_witness_inner]
 63611    rfl
 63612  
 63613  theorem tail_witness_ne_zero : tailWitness P ≠ 0 := by
 63614    intro h
 63615    have hn := tail_witness_norm_sq (P := P)
 63616    rw [h,norm_zero,zero_pow (by decide : 2 ≠ 0)] at hn
 63617    have hp := mul_pos (P.pos 0) (sub_pos.mpr (P.lt_one 0))
 63618    linarith
 63619  
 63620  theorem tail_not_cyclic :
 63621      ¬ Dense ((fun x : TowerHilbert P →L[ℂ] TowerHilbert P => x (hOmega P)) ''
 63622        (chainTailClosure P 1 : Set (TowerHilbert P →L[ℂ] TowerHilbert P))) := by
 63623    intro hd
 63624    have hclosed : IsClosed {v : TowerHilbert P | inner ℂ (tailWitness P) v = 0} :=
 63625      isClosed_eq (continuous_const.inner continuous_id) continuous_const
 63626    have hsub : ((fun x : TowerHilbert P →L[ℂ] TowerHilbert P => x (hOmega P)) ''
 63627        (chainTailClosure P 1 : Set (TowerHilbert P →L[ℂ] TowerHilbert P))) ⊆
 63628        {v : TowerHilbert P | inner ℂ (tailWitness P) v=0} := by
 63629      rintro _ ⟨x,hx,rfl⟩
 63630      exact tail_witness_orthogonal x hx
 63631    have hz := closure_minimal hsub hclosed (hd (tailWitness P))
 63632    exact tail_witness_ne_zero (inner_self_eq_zero.mp hz)
 63633  
 63634  #print axioms tail_prefix_expectation_scalar
 63635  #print axioms tail_mark_factorization
 63636  #print axioms tail_witness_orthogonal
 63637  #print axioms tail_witness_inner
 63638  #print axioms tail_witness_norm_sq
 63639  #print axioms tail_witness_ne_zero
 63640  #print axioms tail_not_cyclic
 63641  end
 63642  end ChatgptAudit
 63643  ''',
 63644      "TGLExt/CovariantScalarConservation.lean":
 63645  r'''-- ---------------------------------------------------------------------
 63646  -- PEDRA DA BANCADA CHATGPT — ENTREGA_008 (05-06/09/2026), transposta em 06/09/2026
 63647  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 63648  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 63649  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 63650  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 63651  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 63652  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 63653  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 63654  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 63655  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 63656  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 63657  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 63658  -- ---------------------------------------------------------------------
 63659  import TGLExt.MetricCompatibleJet
 63660  import Mathlib.Analysis.Calculus.MeanValue
 63661  
 63662  set_option autoImplicit false
 63663  set_option maxHeartbeats 1800000
 63664  namespace ChatgptAudit
 63665  open Matrix Filter Topology
 63666  noncomputable section
 63667  
 63668  abbrev Coordinate4 := Fin 4 → ℝ
 63669  abbrev TensorField4 := Coordinate4 → Matrix (Fin 4) (Fin 4) ℝ
 63670  
 63671  def coordinatePartial (f : Coordinate4 → ℝ) (x : Coordinate4) (i : Fin 4) : ℝ :=
 63672    fderiv ℝ f x (Pi.single i 1)
 63673  
 63674  def tensorFieldJet (A : TensorField4) (x : Coordinate4) (i : Fin 4) : Matrix (Fin 4) (Fin 4) ℝ :=
 63675    fun j k => coordinatePartial (fun y => A y j k) x i
 63676  
 63677  def tensorFieldDivergence (gInv : TensorField4)
 63678      (Gamma : Coordinate4 → Fin 4 → Matrix (Fin 4) (Fin 4) ℝ)
 63679      (A : TensorField4) (x : Coordinate4) (j : Fin 4) : ℝ :=
 63680    tensorJetDivergence (gInv x) (A x) (tensorFieldJet A x) (Gamma x) j
 63681  
 63682  theorem coordinatePartial_mul (f g : Coordinate4 → ℝ) (x : Coordinate4)
 63683      (hf : DifferentiableAt ℝ f x) (hg : DifferentiableAt ℝ g x) (i : Fin 4) :
 63684      coordinatePartial (fun y => f y*g y) x i = coordinatePartial f x i*g x+f x*coordinatePartial g x i := by
 63685    simp only [coordinatePartial,fderiv_fun_mul hf hg,_root_.add_apply,_root_.smul_apply,smul_eq_mul]
 63686    ring
 63687  
 63688  theorem tensorFieldJet_smul (f : Coordinate4 → ℝ) (g : TensorField4) (x : Coordinate4)
 63689      (hf : DifferentiableAt ℝ f x) (hg : ∀ j k, DifferentiableAt ℝ (fun y => g y j k) x) :
 63690      tensorFieldJet (fun y => f y • g y) x =
 63691        fun i => coordinatePartial f x i • g x+f x • tensorFieldJet g x i := by
 63692    funext i
 63693    ext j k
 63694    exact coordinatePartial_mul f (fun y => g y j k) x hf (hg j k) i
 63695  
 63696  theorem tensorFieldJet_congr_on (U : Set Coordinate4) (hU : IsOpen U)
 63697      (A B : TensorField4) (hAB : Set.EqOn A B U) (x : Coordinate4) (hx : x∈U) :
 63698      tensorFieldJet A x=tensorFieldJet B x := by
 63699    funext i
 63700    ext j k
 63701    have he : (fun y => A y j k) =ᶠ[𝓝 x] (fun y => B y j k) := by
 63702      filter_upwards [hU.mem_nhds hx] with y hy
 63703      rw [hAB hy]
 63704    exact congrArg (fun L : Coordinate4 →L[ℝ] ℝ => L (Pi.single i 1)) he.fderiv_eq
 63705  
 63706  theorem tensorFieldDivergence_congr_on (U : Set Coordinate4) (hU : IsOpen U)
 63707      (gInv : TensorField4) (Gamma : Coordinate4 → Fin 4 → Matrix (Fin 4) (Fin 4) ℝ)
 63708      (A B : TensorField4) (hAB : Set.EqOn A B U) (x : Coordinate4) (hx : x∈U) :
 63709      tensorFieldDivergence gInv Gamma A x=tensorFieldDivergence gInv Gamma B x := by
 63710    funext j
 63711    rw [tensorFieldDivergence,tensorFieldDivergence,hAB hx,tensorFieldJet_congr_on U hU A B hAB x hx]
 63712  
 63713  theorem tensorFieldJet_symmetric_on (U : Set Coordinate4) (hU : IsOpen U)
 63714      (g : TensorField4) (hg : ∀ x∈U, (g x)ᵀ=g x) (x : Coordinate4) (hx : x∈U) (i : Fin 4) :
 63715      (tensorFieldJet g x i)ᵀ=tensorFieldJet g x i := by
 63716    ext j k
 63717    have he : (fun y => g y k j) =ᶠ[𝓝 x] (fun y => g y j k) := by
 63718      filter_upwards [hU.mem_nhds hx] with y hy
 63719      exact congrArg (fun A : Matrix (Fin 4) (Fin 4) ℝ => A j k) (hg y hy)
 63720    exact congrArg (fun L : Coordinate4 →L[ℝ] ℝ => L (Pi.single i 1)) he.fderiv_eq
 63721  
 63722  theorem partials_zero_implies_fderiv_zero (f : Coordinate4 → ℝ) (x : Coordinate4)
 63723      (hz : ∀ i, coordinatePartial f x i=0) : fderiv ℝ f x=0 := by
 63724    ext v
 63725    have hv : v=∑ i : Fin 4, v i • Pi.single i (1:ℝ) := by
 63726      ext j
 63727      simp [Pi.single_apply]
 63728    rw [hv,map_sum]
 63729    simp only [map_smul,show ∀ i, fderiv ℝ f x (Pi.single i 1)=0 from hz,smul_zero,Finset.sum_const_zero]
 63730    rfl
 63731  
 63732  theorem pure_trace_field_divergence (g gInv : TensorField4)
 63733      (Gamma : Coordinate4 → Fin 4 → Matrix (Fin 4) (Fin 4) ℝ)
 63734      (f : Coordinate4 → ℝ) (x : Coordinate4)
 63735      (hf : DifferentiableAt ℝ f x) (hg : ∀ j k, DifferentiableAt ℝ (fun y => g y j k) x)
 63736      (hInv : gInv x*g x=1)
 63737      (hmetric : ∀ i, covariantTensorJet (g x) (tensorFieldJet g x) (Gamma x) i=0) (j : Fin 4) :
 63738      tensorFieldDivergence gInv Gamma (fun y => f y • g y) x j=coordinatePartial f x j := by
 63739    rw [tensorFieldDivergence,tensorFieldJet_smul f g x hf hg]
 63740    exact divergence_pure_trace_jet (g x) (gInv x) hInv (tensorFieldJet g x) (Gamma x) hmetric
 63741      (f x) (coordinatePartial f x) j
 63742  
 63743  theorem conserved_pure_trace_is_constant (U : Set Coordinate4) (hU : IsOpen U)
 63744      (hconn : IsPreconnected U) (g gInv : TensorField4)
 63745      (Gamma : Coordinate4 → Fin 4 → Matrix (Fin 4) (Fin 4) ℝ)
 63746      (f : Coordinate4 → ℝ) (hf : DifferentiableOn ℝ f U)
 63747      (hg : ∀ j k, DifferentiableOn ℝ (fun y => g y j k) U)
 63748      (hInv : ∀ x∈U, gInv x*g x=1)
 63749      (hmetric : ∀ x∈U, ∀ i, covariantTensorJet (g x) (tensorFieldJet g x) (Gamma x) i=0)
 63750      (hdiv : ∀ x∈U, ∀ j, tensorFieldDivergence gInv Gamma (fun y => f y • g y) x j=0) :
 63751      ∃ c : ℝ, ∀ x∈U, f x=c := by
 63752    apply hU.exists_is_const_of_fderiv_eq_zero hconn hf
 63753    intro x hx
 63754    apply partials_zero_implies_fderiv_zero
 63755    intro j
 63756    rw [← pure_trace_field_divergence g gInv Gamma f x (hf.differentiableAt (hU.mem_nhds hx))
 63757      (fun i k => (hg i k).differentiableAt (hU.mem_nhds hx)) (hInv x hx) (hmetric x hx) j]
 63758    exact hdiv x hx j
 63759  
 63760  #print axioms coordinatePartial_mul
 63761  #print axioms tensorFieldJet_smul
 63762  #print axioms tensorFieldJet_congr_on
 63763  #print axioms tensorFieldDivergence_congr_on
 63764  #print axioms tensorFieldJet_symmetric_on
 63765  #print axioms partials_zero_implies_fderiv_zero
 63766  #print axioms pure_trace_field_divergence
 63767  #print axioms conserved_pure_trace_is_constant
 63768  end
 63769  end ChatgptAudit
 63770  ''',
 63771      "TGLExt/GeneralTensorReconstruction.lean":
 63772  r'''-- ---------------------------------------------------------------------
 63773  -- PEDRA DA BANCADA CHATGPT — ENTREGA_008 (05-06/09/2026), transposta em 06/09/2026
 63774  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 63775  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 63776  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 63777  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 63778  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 63779  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 63780  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 63781  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 63782  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 63783  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 63784  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 63785  -- ---------------------------------------------------------------------
 63786  import TGLExt.LorentzMetricField
 63787  import TGLExt.MetricFieldConnection
 63788  import TGLExt.TensorFieldLinearity
 63789  
 63790  set_option autoImplicit false
 63791  set_option maxHeartbeats 1800000
 63792  namespace ChatgptAudit
 63793  open Matrix
 63794  noncomputable section
 63795  
 63796  theorem conserved_null_tensor_is_constant_metric_multiple
 63797      (U : Set Coordinate4) (hU : IsOpen U) (hconn : IsPreconnected U)
 63798      (E D A : TensorField4)
 63799      (hED : ∀ x∈U, E x*D x=1) (hDE : ∀ x∈U, D x*E x=1)
 63800      (hE : ∀ i j, DifferentiableOn ℝ (fun x => E x i j) U)
 63801      (hD : ∀ i j, DifferentiableOn ℝ (fun x => D x i j) U)
 63802      (hA : ∀ i j, DifferentiableOn ℝ (fun x => A x i j) U)
 63803      (hs : ∀ x∈U, (A x)ᵀ=A x)
 63804      (hn : ∀ x∈U, ∀ v, tensorQuad (frameMetricField E x) v=0 → tensorQuad (A x) v=0)
 63805      (hd : ∀ x∈U, ∀ j, tensorFieldDivergence (inverseFrameMetricField D)
 63806        (leviCivitaField (frameMetricField E) (inverseFrameMetricField D)) A x j=0) :
 63807      ∃ c : ℝ, ∀ x∈U, A x=c • frameMetricField E x := by
 63808    have heq : Set.EqOn A (fun x => frameScalar D A x • frameMetricField E x) U := by
 63809      intro x hx
 63810      exact null_tensor_eq_frame_scalar E D A x (hED x hx) (hDE x hx) (hs x hx) (hn x hx)
 63811    have hdiv : ∀ x∈U, ∀ j, tensorFieldDivergence (inverseFrameMetricField D)
 63812        (leviCivitaField (frameMetricField E) (inverseFrameMetricField D))
 63813        (fun x => frameScalar D A x • frameMetricField E x) x j=0 := by
 63814      intro x hx j
 63815      rw [← tensorFieldDivergence_congr_on U hU (inverseFrameMetricField D)
 63816        (leviCivitaField (frameMetricField E) (inverseFrameMetricField D)) A
 63817        (fun x => frameScalar D A x • frameMetricField E x) heq x hx]
 63818      exact hd x hx j
 63819    obtain ⟨c,hc⟩ := levi_civita_conserved_scalar_is_constant U hU hconn
 63820      (frameMetricField E) (inverseFrameMetricField D)
 63821      (fun x _ => frame_metric_symmetric E x)
 63822      (fun x hx => inverse_frame_metric_left E D x (hED x hx) (hDE x hx))
 63823      (fun x hx => inverse_frame_metric_right E D x (hED x hx) (hDE x hx))
 63824      (frameScalar D A) (frame_scalar_differentiableOn U D A hD hA)
 63825      (frame_metric_differentiableOn U E hE) hdiv
 63826    refine ⟨c,?_⟩
 63827    intro x hx
 63828    exact (heq hx).trans (congrArg (fun z : ℝ => z • frameMetricField E x) (hc x hx))
 63829  
 63830  theorem conserved_null_balance_has_constant_term
 63831      (U : Set Coordinate4) (hU : IsOpen U) (hconn : IsPreconnected U)
 63832      (E D G T : TensorField4) (coupling : ℝ)
 63833      (hED : ∀ x∈U, E x*D x=1) (hDE : ∀ x∈U, D x*E x=1)
 63834      (hE : ∀ i j, DifferentiableOn ℝ (fun x => E x i j) U)
 63835      (hD : ∀ i j, DifferentiableOn ℝ (fun x => D x i j) U)
 63836      (hG : ∀ i j, DifferentiableOn ℝ (fun x => G x i j) U)
 63837      (hT : ∀ i j, DifferentiableOn ℝ (fun x => T x i j) U)
 63838      (hsG : ∀ x∈U, (G x)ᵀ=G x) (hsT : ∀ x∈U, (T x)ᵀ=T x)
 63839      (hn : ∀ x∈U, ∀ v, tensorQuad (frameMetricField E x) v=0 →
 63840        tensorQuad (G x-coupling • T x) v=0)
 63841      (hdG : ∀ x∈U, ∀ j, tensorFieldDivergence (inverseFrameMetricField D)
 63842        (leviCivitaField (frameMetricField E) (inverseFrameMetricField D)) G x j=0)
 63843      (hdT : ∀ x∈U, ∀ j, tensorFieldDivergence (inverseFrameMetricField D)
 63844        (leviCivitaField (frameMetricField E) (inverseFrameMetricField D)) T x j=0) :
 63845      ∃ cosmological : ℝ, ∀ x∈U, G x+cosmological • frameMetricField E x=coupling • T x := by
 63846    have hA : ∀ i j, DifferentiableOn ℝ (fun x => (G x-coupling • T x) i j) U := by
 63847      intro i j
 63848      exact (hG i j).sub ((hT i j).const_mul coupling)
 63849    have hs : ∀ x∈U, (G x-coupling • T x)ᵀ=G x-coupling • T x := by
 63850      intro x hx
 63851      simp only [Matrix.transpose_sub,Matrix.transpose_smul,hsG x hx,hsT x hx]
 63852    have hd : ∀ x∈U, ∀ j, tensorFieldDivergence (inverseFrameMetricField D)
 63853        (leviCivitaField (frameMetricField E) (inverseFrameMetricField D))
 63854        (fun y => G y-coupling • T y) x j=0 := by
 63855      intro x hx j
 63856      have hgAt : ∀ i k, DifferentiableAt ℝ (fun y => G y i k) x :=
 63857        fun i k => (hG i k).differentiableAt (hU.mem_nhds hx)
 63858      have htAt : ∀ i k, DifferentiableAt ℝ (fun y => T y i k) x :=
 63859        fun i k => (hT i k).differentiableAt (hU.mem_nhds hx)
 63860      rw [tensorFieldDivergence_sub _ _ G (fun y => coupling • T y) x hgAt
 63861        (fun i k => (htAt i k).const_mul coupling) j,
 63862        tensorFieldDivergence_const_smul _ _ coupling T x htAt j,hdG x hx j,hdT x hx j,
 63863        mul_zero,sub_zero]
 63864    obtain ⟨c,hc⟩ := conserved_null_tensor_is_constant_metric_multiple U hU hconn E D
 63865      (fun x => G x-coupling • T x) hED hDE hE hD hA hs hn hd
 63866    refine ⟨-c,?_⟩
 63867    intro x hx
 63868    rw [neg_smul,← hc x hx]
 63869    abel
 63870  
 63871  #print axioms conserved_null_tensor_is_constant_metric_multiple
 63872  #print axioms conserved_null_balance_has_constant_term
 63873  end
 63874  end ChatgptAudit
 63875  ''',
 63876      "TGLExt/LorentzMetricField.lean":
 63877  r'''-- ---------------------------------------------------------------------
 63878  -- PEDRA DA BANCADA CHATGPT — ENTREGA_008 (05-06/09/2026), transposta em 06/09/2026
 63879  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 63880  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 63881  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 63882  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 63883  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 63884  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 63885  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 63886  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 63887  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 63888  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 63889  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
````
