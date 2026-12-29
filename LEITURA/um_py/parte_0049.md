<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 49 de 484 · reading edition, part 49 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 61.242 a 62.553 do um.py; bytes [3485580, 3556370) da fonte (o original exato desta faixa: `curl -L -r 3485580-3556369 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0048.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0050.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0049.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 61242        eta (inducedArea (frameMetricField flatSolder) flatConstructedScreen.curve
 61243          flatConstructedScreen.screen.vectors) t/t^2) (𝓝[<] 0) (𝓝 0) := by
 61244    have hG : SmoothConnectionOn univ (frameLeviCivita flatSolder flatSolder) := by
 61245      rw [flat_connection_zero]
 61246      exact fun _ _ _ => contDiffOn_const
 61247    have ht : ∀ i j k, frameLeviCivita flatSolder flatSolder 0 i k j=
 61248        frameLeviCivita flatSolder flatSolder 0 j k i := by
 61249      simp only [flat_connection_zero,Matrix.zero_apply,implies_true]
 61250    intro hh
 61251    have he := (cutoff_area_matching_iff_ricci flatConstructedScreen
 61252      (inverseFrameMetricField flatSolder) constantTimeCovector P q hP N eta isOpen_univ
 61253      (frame_metric_smooth univ flatSolder flat_solder_smooth) hG ht flat_control_null).mp hh
 61254    change eta*tensorQuad (coordinateRicci (frameLeviCivita flatSolder flatSolder) 0)
 61255      horizonControlDirection=2*Real.pi*tensorQuad (gibbsFlatMatter (siteW q) 0) horizonControlDirection at he
 61256    rw [flat_ricci_zero,gibbs_flat_null_value] at he
 61257    have hpC : 0<gibbsCoupling (siteW q) := div_pos (stationary_site_variance_positive P q hP hq) Real.pi_pos
 61258    have hpos : 0<2*Real.pi*gibbsCoupling (siteW q) := by positivity
 61259    have hz : tensorQuad (0 : Tensor4) horizonControlDirection=0 := by simp [tensorQuad]
 61260    rw [hz,mul_zero] at he
 61261    linarith
 61262  
 61263  #print axioms half_site_equal
 61264  #print axioms half_gibbs_affinity
 61265  #print axioms half_thermal_vectors_fixed
 61266  #print axioms half_thermal_variance_zero
 61267  #print axioms third_thermal_vectors_not_cauchy
 61268  #print axioms third_thermal_coupling_unbounded
 61269  #print axioms cutoff_heat_matching
 61270  #print axioms cutoff_area_matching_iff_ricci
 61271  #print axioms cutoff_flat_heat_matching
 61272  #print axioms cutoff_flat_area_not_matching
 61273  end
 61274  end ChatgptAudit.Thermal025
 61275  ''',
 61276      "TGLExt/TowerThermalOverlap.lean":
 61277  r'''-- ---------------------------------------------------------------------
 61278  -- PEDRA DA BANCADA CHATGPT — ENTREGA_025 (06/09/2026), transposta em 06/09/2026
 61279  -- Lote 024..026: a perturbacao de GIBBS realizada no mesmo Hilbert da torre (estado fiel,
 61280  --   normalizado, distinto da orbita modular; resposta quadratica; calor/fonte por normalizacao);
 61281  --   o LIMITE TERMICO: para perfil constante nao tracial a preparacao NAO tem limite em norma
 61282  --   (nao-Cauchy) e o acoplamento da torre e ilimitado; corte com escala escolhida; AFINIDADE:
 61283  --   criterio exato (Cauchy <=> afinidade-limite > 0), estado global no Hilbert original, fiel e
 61284  --   ciclico; perfil gradual (muda em infinitos sitios, ainda fiel). Estatuto [REAL / INPUT / OPEN]:
 61285  --   selecao fisica, area, H3 dinamico, dimensao/assinatura, globalizacao e a classificacao geral
 61286  --   dos estados normais (disjuncao) seguem INPUT/OPEN — a bancada NAO promoveu nao-Cauchy a teorema
 61287  --   geral de disjuncao nem importou Kakutani.
 61288  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100%; manifestos 202/206/220;
 61289  --   3/3 auditores da bancada exit 0; recompilacao INDEPENDENTE 22/22, axiomas no trio; guarda de
 61290  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 61291  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 61292  -- ---------------------------------------------------------------------
 61293  import TGLExt.GibbsAffinity
 61294  
 61295  set_option autoImplicit false
 61296  set_option maxHeartbeats 16000000
 61297  namespace ChatgptAudit.Thermal025
 61298  open Matrix Filter Topology Set TGLExt ChatgptAudit.Thermal024
 61299  noncomputable section
 61300  
 61301  theorem tower_gibbs_omega_overlap (P : SiteProfile) (N : ℕ) (s : ℝ) :
 61302      inner ℂ (hOmega P) (towerGibbsVector P N s)=(gibbsAffinity (towerW P N) s:ℂ) := by
 61303    change omegaState P (towerPi P (gibbsFilter (towerW P N) s))=_
 61304    rw [omegaState_pi]
 61305    simp only [tState,gibbsFilter,Matrix.diagonal_apply_eq,←Complex.ofReal_mul,←Complex.ofReal_sum,
 61306      gibbs_filter_affinity _ (towerW_pos P N)]
 61307  
 61308  theorem tower_gibbs_affinity_uniform (P : SiteProfile) (q : ℝ) (hP : ∀ n, P.w n=q) (s : ℝ) (N : ℕ) :
 61309      gibbsAffinity (towerW P N) s=(gibbsAffinity (siteW q) s)^(N+1) := by
 61310    induction N with
 61311    | zero =>
 61312      change gibbsAffinity (siteW (P.w 0)) s=(gibbsAffinity (siteW q) s)^1
 61313      rw [hP,pow_one]
 61314    | succ N ih =>
 61315      change gibbsAffinity (productWeights (towerW P N) (siteW (P.w (N+1)))) s=_
 61316      rw [gibbs_affinity_product _ _ (towerW_pos P N) (siteW_pos (P.pos _) (P.lt_one _)),
 61317        ih,hP]
 61318      exact (pow_succ _ (N+1)).symm
 61319  
 61320  theorem tower_gibbs_uniform_overlap (P : SiteProfile) (q : ℝ) (hP : ∀ n, P.w n=q) (s : ℝ) (N : ℕ) :
 61321      inner ℂ (hOmega P) (towerGibbsVector P N s)=(((gibbsAffinity (siteW q) s)^(N+1):ℝ):ℂ) := by
 61322    rw [tower_gibbs_omega_overlap,tower_gibbs_affinity_uniform P q hP]
 61323  
 61324  theorem tower_step_diagonal {N : ℕ} (f : chainIdx N → ℂ) :
 61325      towerStep (Matrix.diagonal f)=Matrix.diagonal (fun x : chainIdx (N+1) => f x.1) := by
 61326    unfold towerStep
 61327    rw [←Matrix.diagonal_one,Matrix.diagonal_kronecker_diagonal]
 61328    simp only [mul_one]
 61329  
 61330  theorem tower_local_vectors_inner (P : SiteProfile) {L N : ℕ} (hLN : L≤N)
 61331      (a : Matrix (chainIdx L) (chainIdx L) ℂ) (b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 61332      inner ℂ (towerPi P a (hOmega P)) (towerPi P b (hOmega P))=
 61333        tInner P N (tPush hLN a) b := by
 61334    rw [towerPi_omega,towerPi_omega,UniformSpace.Completion.inner_coe,towerPre_inner_def,
 61335      innerPre_tof_at hLN (le_refl N),tPush_self]
 61336  
 61337  theorem tower_gibbs_successive_overlap (P : SiteProfile) (N : ℕ) (s : ℝ) :
 61338      inner ℂ (towerGibbsVector P N s) (towerGibbsVector P (N+1) s)=
 61339        (gibbsAffinity (siteW (P.w (N+1))) s:ℂ) := by
 61340    unfold towerGibbsVector
 61341    rw [tower_local_vectors_inner P (Nat.le_succ N),tPush_succ (le_refl N) (Nat.le_succ N),tPush_self]
 61342    rw [tInner,←towerStep_star,gibbs_filter_self_adjoint]
 61343    simp only [tState,gibbsFilter,tower_step_diagonal,Matrix.diagonal_mul_diagonal,
 61344      Matrix.diagonal_apply_eq,Fintype.sum_prod_type]
 61345    have hamp : ∀ i j,
 61346        Real.sqrt (gibbsWeights (towerW P (N+1)) s (i,j)/towerW P (N+1) (i,j))=
 61347          Real.sqrt (gibbsWeights (towerW P N) s i/towerW P N i)*
 61348          Real.sqrt (gibbsWeights (siteW (P.w (N+1))) s j/siteW (P.w (N+1)) j) := by
 61349      intro i j
 61350      exact gibbs_amplitude_product _ _ (towerW_pos P N) (siteW_pos (P.pos _) (P.lt_one _)) s i j
 61351    have he : ∀ i j,
 61352        (towerW P (N+1) (i,j):ℂ)*
 61353          ((Real.sqrt (gibbsWeights (towerW P N) s i/towerW P N i):ℂ)*
 61354            (Real.sqrt (gibbsWeights (towerW P (N+1)) s (i,j)/towerW P (N+1) (i,j)):ℂ))=
 61355        (((towerW P N i*(Real.sqrt (gibbsWeights (towerW P N) s i/towerW P N i))^2)*
 61356          (siteW (P.w (N+1)) j*Real.sqrt
 61357            (gibbsWeights (siteW (P.w (N+1))) s j/siteW (P.w (N+1)) j)):ℝ):ℂ) := by
 61358      intro i j
 61359      rw [hamp]
 61360      rw [show towerW P (N+1) (i,j)=towerW P N i*siteW (P.w (N+1)) j from rfl]
 61361      push_cast
 61362      ring
 61363    simp only [he,gibbs_filter_weighted_square _ (towerW_pos P N),←Complex.ofReal_sum,
 61364      ←Finset.mul_sum,←Finset.sum_mul,gibbs_weights_normalized _ (towerW_pos P N),one_mul,
 61365      gibbs_filter_affinity _ (siteW_pos (P.pos _) (P.lt_one _))]
 61366  
 61367  theorem tower_gibbs_successive_distance (P : SiteProfile) (N : ℕ) (s : ℝ) :
 61368      ‖towerGibbsVector P N s-towerGibbsVector P (N+1) s‖^2=
 61369        2-2*gibbsAffinity (siteW (P.w (N+1))) s := by
 61370    rw [norm_sub_sq (𝕜 := ℂ),tower_gibbs_vector_norm,tower_gibbs_vector_norm,tower_gibbs_successive_overlap]
 61371    change (1:ℝ)^2-2*gibbsAffinity (siteW (P.w (N+1))) s+1^2=_
 61372    ring
 61373  
 61374  theorem nontracial_site_affinity_lt_one (P : SiteProfile) (q : ℝ) (hP : ∀ n, P.w n=q)
 61375      (s : ℝ) (hS : s≠0) (hq : q≠1/2) : gibbsAffinity (siteW q) s<1 := by
 61376    have h0 : 0<q := by rw [←hP 0]; exact P.pos 0
 61377    have h1 : q<1 := by rw [←hP 0]; exact P.lt_one 0
 61378    apply gibbs_affinity_lt_one _ (siteW_pos h0 h1) (siteW_sum q) s hS
 61379    refine ⟨0,1,?_⟩
 61380    change q≠1-q
 61381    intro he
 61382    apply hq
 61383    linarith
 61384  
 61385  theorem thermal_uniform_overlap_tends_zero (P : SiteProfile) (q : ℝ) (hP : ∀ n, P.w n=q)
 61386      (s : ℝ) (hS : s≠0) (hq : q≠1/2) :
 61387      Tendsto (fun N : ℕ => (inner ℂ (hOmega P) (towerGibbsVector P N s)).re) atTop (𝓝 0) := by
 61388    have h0 : 0<q := by rw [←hP 0]; exact P.pos 0
 61389    have h1 : q<1 := by rw [←hP 0]; exact P.lt_one 0
 61390    have hp := gibbs_affinity_positive (siteW q) (siteW_pos h0 h1) s
 61391    have hl := nontracial_site_affinity_lt_one P q hP s hS hq
 61392    have ht := (tendsto_pow_atTop_nhds_zero_of_lt_one hp.le hl).comp (tendsto_add_atTop_nat 1)
 61393    simpa only [tower_gibbs_uniform_overlap P q hP,Complex.ofReal_re,Function.comp_def] using ht
 61394  
 61395  theorem thermal_vectors_no_norm_limit (P : SiteProfile) (q : ℝ) (hP : ∀ n, P.w n=q)
 61396      (s : ℝ) (hS : s≠0) (hq : q≠1/2) (v : TowerHilbert P) :
 61397      ¬Tendsto (fun N : ℕ => towerGibbsVector P N s) atTop (𝓝 v) := by
 61398    intro ht
 61399    have hsuc := ht.comp (tendsto_add_atTop_nat 1)
 61400    have hd := (ht.sub hsuc).norm.pow 2
 61401    have hz : Tendsto (fun _N : ℕ => 2-2*gibbsAffinity (siteW q) s) atTop (𝓝 0) := by
 61402      simpa only [Function.comp_def,tower_gibbs_successive_distance,hP,sub_self,norm_zero,zero_pow (by decide : 2≠0)] using hd
 61403    have he : 2-2*gibbsAffinity (siteW q) s=0 := tendsto_nhds_unique tendsto_const_nhds hz
 61404    have hlt := nontracial_site_affinity_lt_one P q hP s hS hq
 61405    linarith
 61406  
 61407  theorem thermal_vectors_not_cauchy (P : SiteProfile) (q : ℝ) (hP : ∀ n, P.w n=q)
 61408      (s : ℝ) (hS : s≠0) (hq : q≠1/2) :
 61409      ¬CauchySeq (fun N : ℕ => towerGibbsVector P N s) := by
 61410    intro hc
 61411    obtain ⟨v,hv⟩ := cauchySeq_tendsto_of_complete hc
 61412    exact thermal_vectors_no_norm_limit P q hP s hS hq v hv
 61413  
 61414  #print axioms tower_gibbs_omega_overlap
 61415  #print axioms tower_gibbs_affinity_uniform
 61416  #print axioms tower_gibbs_uniform_overlap
 61417  #print axioms tower_step_diagonal
 61418  #print axioms tower_local_vectors_inner
 61419  #print axioms tower_gibbs_successive_overlap
 61420  #print axioms tower_gibbs_successive_distance
 61421  #print axioms nontracial_site_affinity_lt_one
 61422  #print axioms thermal_uniform_overlap_tends_zero
 61423  #print axioms thermal_vectors_no_norm_limit
 61424  #print axioms thermal_vectors_not_cauchy
 61425  end
 61426  end ChatgptAudit.Thermal025
 61427  ''',
 61428      "TGLExt/TowerThermalProfile.lean":
 61429  r'''-- ---------------------------------------------------------------------
 61430  -- PEDRA DA BANCADA CHATGPT — ENTREGA_025 (06/09/2026), transposta em 06/09/2026
 61431  -- Lote 024..026: a perturbacao de GIBBS realizada no mesmo Hilbert da torre (estado fiel,
 61432  --   normalizado, distinto da orbita modular; resposta quadratica; calor/fonte por normalizacao);
 61433  --   o LIMITE TERMICO: para perfil constante nao tracial a preparacao NAO tem limite em norma
 61434  --   (nao-Cauchy) e o acoplamento da torre e ilimitado; corte com escala escolhida; AFINIDADE:
 61435  --   criterio exato (Cauchy <=> afinidade-limite > 0), estado global no Hilbert original, fiel e
 61436  --   ciclico; perfil gradual (muda em infinitos sitios, ainda fiel). Estatuto [REAL / INPUT / OPEN]:
 61437  --   selecao fisica, area, H3 dinamico, dimensao/assinatura, globalizacao e a classificacao geral
 61438  --   dos estados normais (disjuncao) seguem INPUT/OPEN — a bancada NAO promoveu nao-Cauchy a teorema
 61439  --   geral de disjuncao nem importou Kakutani.
 61440  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100%; manifestos 202/206/220;
 61441  --   3/3 auditores da bancada exit 0; recompilacao INDEPENDENTE 22/22, axiomas no trio; guarda de
 61442  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 61443  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 61444  -- ---------------------------------------------------------------------
 61445  import TGLExt.GibbsProductVariance
 61446  
 61447  set_option autoImplicit false
 61448  set_option maxHeartbeats 12000000
 61449  namespace ChatgptAudit.Thermal025
 61450  open Matrix Filter Topology Set TGLExt ChatgptAudit.Thermal024
 61451  noncomputable section
 61452  
 61453  def thermalProfile (P : SiteProfile) (s : ℝ) : SiteProfile where
 61454    w n := gibbsWeights (siteW (P.w n)) s 0
 61455    pos n := gibbs_weights_positive _ (siteW_pos (P.pos n) (P.lt_one n)) s 0
 61456    lt_one n := by
 61457      have hs := gibbs_weights_normalized (siteW (P.w n)) (siteW_pos (P.pos n) (P.lt_one n)) s
 61458      rw [Fin.sum_univ_two] at hs
 61459      have h1 := gibbs_weights_positive _ (siteW_pos (P.pos n) (P.lt_one n)) s 1
 61460      linarith
 61461  
 61462  theorem thermal_profile_site (P : SiteProfile) (s : ℝ) (n : ℕ) :
 61463      siteW ((thermalProfile P s).w n)=gibbsWeights (siteW (P.w n)) s := by
 61464    have hs := gibbs_weights_normalized (siteW (P.w n)) (siteW_pos (P.pos n) (P.lt_one n)) s
 61465    rw [Fin.sum_univ_two] at hs
 61466    funext i
 61467    fin_cases i
 61468    · rfl
 61469    · change 1-gibbsWeights (siteW (P.w n)) s 0=gibbsWeights (siteW (P.w n)) s 1
 61470      linarith
 61471  
 61472  theorem thermal_profile_zero (P : SiteProfile) (n : ℕ) :
 61473      (thermalProfile P 0).w n=P.w n := by
 61474    change gibbsWeights (siteW (P.w n)) 0 0=P.w n
 61475    rw [gibbs_weights_zero _ (siteW_sum _)]
 61476    rfl
 61477  
 61478  theorem thermal_profile_tower_weights (P : SiteProfile) (s : ℝ) (N : ℕ) :
 61479      towerW (thermalProfile P s) N=gibbsWeights (towerW P N) s := by
 61480    induction N with
 61481    | zero => exact thermal_profile_site P s 0
 61482    | succ N ih =>
 61483      change productWeights (towerW (thermalProfile P s) N) (siteW ((thermalProfile P s).w (N+1)))=
 61484        gibbsWeights (productWeights (towerW P N) (siteW (P.w (N+1)))) s
 61485      rw [ih,thermal_profile_site,gibbs_weights_product _ _ (towerW_pos P N)
 61486        (siteW_pos (P.pos _) (P.lt_one _))]
 61487  
 61488  theorem thermal_global_local_state (P : SiteProfile) (s : ℝ) (N : ℕ)
 61489      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 61490      omegaState (thermalProfile P s) (towerPi (thermalProfile P s) a)=
 61491        towerGibbsState P N s (towerPi P a) := by
 61492    rw [omegaState_pi,tower_gibbs_local_state]
 61493    unfold tState
 61494    rw [thermal_profile_tower_weights]
 61495  
 61496  theorem thermal_tower_marginal (P : SiteProfile) (s : ℝ) {L N : ℕ} (hLN : L≤N)
 61497      (a : Matrix (chainIdx L) (chainIdx L) ℂ) :
 61498      towerGibbsState P N s (towerPi P a)=towerGibbsState P L s (towerPi P a) := by
 61499    calc
 61500      towerGibbsState P N s (towerPi P a)=
 61501          towerGibbsState P N s (towerPi P (tPush hLN a)) := by rw [towerPi_compat]
 61502      _=omegaState (thermalProfile P s) (towerPi (thermalProfile P s) (tPush hLN a)) :=
 61503        (thermal_global_local_state P s N _).symm
 61504      _=omegaState (thermalProfile P s) (towerPi (thermalProfile P s) a) := by rw [towerPi_compat]
 61505      _=towerGibbsState P L s (towerPi P a) := thermal_global_local_state P s L a
 61506  
 61507  theorem thermal_tower_marginal_weights (P : SiteProfile) (s : ℝ) {L N : ℕ} (hLN : L≤N)
 61508      (i : chainIdx L) :
 61509      towerGibbsState P N s (towerPi P (Matrix.diagonal (Pi.single i (1:ℂ))))=
 61510        (gibbsWeights (towerW P L) s i:ℂ) := by
 61511    rw [thermal_tower_marginal P s hLN,tower_gibbs_local_projection]
 61512  
 61513  theorem thermal_global_state_faithful (P : SiteProfile) (s : ℝ)
 61514      (A : TowerHilbert (thermalProfile P s) →L[ℂ] TowerHilbert (thermalProfile P s))
 61515      (hA : A∈theFactorObject (thermalProfile P s))
 61516      (hz : omegaState (thermalProfile P s) (star A*A)=0) : A=0 :=
 61517    omega_definite hA hz
 61518  
 61519  theorem thermal_profile_uniform (P : SiteProfile) (q : ℝ) (hP : ∀ n, P.w n=q) (s : ℝ) (n : ℕ) :
 61520      (thermalProfile P s).w n=gibbsWeights (siteW q) s 0 := by
 61521    simp only [thermalProfile,hP]
 61522  
 61523  theorem thermal_tower_entropy_uniform (P : SiteProfile) (q : ℝ) (hP : ∀ n, P.w n=q) (s : ℝ) (N : ℕ) :
 61524      finiteEntropy (gibbsWeights (towerW P N) s)=
 61525        ((N:ℝ)+1)*finiteEntropy (gibbsWeights (siteW q) s) := by
 61526    have hsite : gibbsWeights (siteW q) s=siteW (gibbsWeights (siteW q) s 0) := by
 61527      have hh := thermal_profile_site P s 0
 61528      simpa only [hP,thermalProfile] using hh.symm
 61529    rw [←thermal_profile_tower_weights]
 61530    change towerEntropy (thermalProfile P s) N=_
 61531    rw [tower_entropy_uniform (thermalProfile P s) (gibbsWeights (siteW q) s 0)
 61532      (thermal_profile_uniform P q hP s),hsite,site_entropy_binary]
 61533    rfl
 61534  
 61535  #print axioms thermalProfile
 61536  #print axioms thermal_profile_site
 61537  #print axioms thermal_profile_zero
 61538  #print axioms thermal_profile_tower_weights
 61539  #print axioms thermal_global_local_state
 61540  #print axioms thermal_tower_marginal
 61541  #print axioms thermal_tower_marginal_weights
 61542  #print axioms thermal_global_state_faithful
 61543  #print axioms thermal_profile_uniform
 61544  #print axioms thermal_tower_entropy_uniform
 61545  end
 61546  end ChatgptAudit.Thermal025
 61547  ''',
 61548      "TGLExt/AffinityProducts.lean":
 61549  r'''-- ---------------------------------------------------------------------
 61550  -- PEDRA DA BANCADA CHATGPT — ENTREGA_026 (06/09/2026), transposta em 06/09/2026
 61551  -- Lote 024..026: a perturbacao de GIBBS realizada no mesmo Hilbert da torre (estado fiel,
 61552  --   normalizado, distinto da orbita modular; resposta quadratica; calor/fonte por normalizacao);
 61553  --   o LIMITE TERMICO: para perfil constante nao tracial a preparacao NAO tem limite em norma
 61554  --   (nao-Cauchy) e o acoplamento da torre e ilimitado; corte com escala escolhida; AFINIDADE:
 61555  --   criterio exato (Cauchy <=> afinidade-limite > 0), estado global no Hilbert original, fiel e
 61556  --   ciclico; perfil gradual (muda em infinitos sitios, ainda fiel). Estatuto [REAL / INPUT / OPEN]:
 61557  --   selecao fisica, area, H3 dinamico, dimensao/assinatura, globalizacao e a classificacao geral
 61558  --   dos estados normais (disjuncao) seguem INPUT/OPEN — a bancada NAO promoveu nao-Cauchy a teorema
 61559  --   geral de disjuncao nem importou Kakutani.
 61560  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100%; manifestos 202/206/220;
 61561  --   3/3 auditores da bancada exit 0; recompilacao INDEPENDENTE 22/22, axiomas no trio; guarda de
 61562  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 61563  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 61564  -- ---------------------------------------------------------------------
 61565  import TGLExt.ProfileOverlapFactorization
 61566  
 61567  set_option autoImplicit false
 61568  set_option maxHeartbeats 16000000
 61569  namespace ChatgptAudit.Profile026
 61570  open Filter Topology Set TGLExt
 61571  noncomputable section
 61572  
 61573  def profileAffinityLimit (P Q : SiteProfile) : ℝ := ⨅ N, profileAffinity P Q N
 61574  def affinityLossSum (P Q : SiteProfile) (N : ℕ) : ℝ :=
 61575    ∑ n ∈ Finset.range (N+1), (1-siteAffinity P Q n)
 61576  
 61577  theorem profile_affinity_antitone (P Q : SiteProfile) : Antitone (profileAffinity P Q) := by
 61578    apply antitone_nat_of_succ_le
 61579    intro N
 61580    rw [profile_affinity_succ]
 61581    exact mul_le_of_le_one_right (profile_affinity_positive P Q N).le (site_affinity_le_one P Q (N+1))
 61582  
 61583  theorem profile_affinity_bddBelow (P Q : SiteProfile) : BddBelow (range (profileAffinity P Q)) :=
 61584    ⟨0,by rintro _ ⟨N,rfl⟩; exact (profile_affinity_positive P Q N).le⟩
 61585  
 61586  theorem profile_affinity_limit_nonnegative (P Q : SiteProfile) : 0≤profileAffinityLimit P Q :=
 61587    le_ciInf (fun N => (profile_affinity_positive P Q N).le)
 61588  
 61589  theorem profile_affinity_limit_le (P Q : SiteProfile) (N : ℕ) :
 61590      profileAffinityLimit P Q≤profileAffinity P Q N :=
 61591    ciInf_le (profile_affinity_bddBelow P Q) N
 61592  
 61593  theorem profile_affinity_tendsto (P Q : SiteProfile) :
 61594      Tendsto (profileAffinity P Q) atTop (𝓝 (profileAffinityLimit P Q)) :=
 61595    tendsto_atTop_ciInf (profile_affinity_antitone P Q) (profile_affinity_bddBelow P Q)
 61596  
 61597  theorem profile_affinity_ratio_tendsto (P Q : SiteProfile)
 61598      (hpos : 0<profileAffinityLimit P Q) :
 61599      Tendsto (fun N => profileAffinityLimit P Q/profileAffinity P Q N) atTop (𝓝 1) := by
 61600    have ht := (tendsto_const_nhds (x := profileAffinityLimit P Q)).div
 61601      (profile_affinity_tendsto P Q) (ne_of_gt hpos)
 61602    rw [div_self (ne_of_gt hpos)] at ht
 61603    convert ht using 1
 61604    rfl
 61605  
 61606  theorem affinity_loss_sum_succ (P Q : SiteProfile) (N : ℕ) :
 61607      affinityLossSum P Q (N+1)=affinityLossSum P Q N+(1-siteAffinity P Q (N+1)) := by
 61608    exact Finset.sum_range_succ _ _
 61609  
 61610  theorem affinity_tail_loss_bound (P Q : SiteProfile) {L N : ℕ} (hLN : L≤N) :
 61611      profileAffinity P Q L-profileAffinity P Q N≤
 61612        profileAffinity P Q L*(affinityLossSum P Q N-affinityLossSum P Q L) := by
 61613    induction N, hLN using Nat.le_induction with
 61614    | base => simp
 61615    | succ N h ih =>
 61616      have hm := mul_le_mul_of_nonneg_right (profile_affinity_antitone P Q h)
 61617        (sub_nonneg.mpr (site_affinity_le_one P Q (N+1)))
 61618      rw [profile_affinity_succ,affinity_loss_sum_succ]
 61619      nlinarith only [ih,hm]
 61620  
 61621  theorem affinity_loss_summable_positive_limit (P Q : SiteProfile)
 61622      (hs : Summable (fun n => 1-siteAffinity P Q n)) :
 61623      0<profileAffinityLimit P Q := by
 61624    have ht : Tendsto (affinityLossSum P Q) atTop (𝓝 (∑' n, (1-siteAffinity P Q n))) := by
 61625      exact hs.hasSum.tendsto_sum_nat.comp (tendsto_add_atTop_nat 1)
 61626    have hc := ht.cauchySeq
 61627    obtain ⟨L,hL⟩ := Metric.cauchySeq_iff'.mp hc (1/2:ℝ) (by norm_num)
 61628    have he : ∀ᶠ N in atTop, profileAffinity P Q L/2≤profileAffinity P Q N := by
 61629      filter_upwards [eventually_ge_atTop L] with N hN
 61630      have hd := hL N hN
 61631      rw [Real.dist_eq] at hd
 61632      have hl : affinityLossSum P Q N-affinityLossSum P Q L<1/2 :=
 61633        lt_of_le_of_lt (le_abs_self _) hd
 61634      have hb := affinity_tail_loss_bound P Q hN
 61635      have hp := profile_affinity_positive P Q L
 61636      nlinarith [mul_pos hp (show 0<1/2-(affinityLossSum P Q N-affinityLossSum P Q L) by linarith)]
 61637    have hb := ge_of_tendsto (profile_affinity_tendsto P Q) he
 61638    exact lt_of_lt_of_le (half_pos (profile_affinity_positive P Q L)) hb
 61639  
 61640  #print axioms profile_affinity_antitone
 61641  #print axioms profile_affinity_bddBelow
 61642  #print axioms profile_affinity_limit_nonnegative
 61643  #print axioms profile_affinity_limit_le
 61644  #print axioms profile_affinity_tendsto
 61645  #print axioms profile_affinity_ratio_tendsto
 61646  #print axioms affinity_loss_sum_succ
 61647  #print axioms affinity_tail_loss_bound
 61648  #print axioms affinity_loss_summable_positive_limit
 61649  end
 61650  end ChatgptAudit.Profile026
 61651  ''',
 61652      "TGLExt/AffinityVectorCriterion.lean":
 61653  r'''-- ---------------------------------------------------------------------
 61654  -- PEDRA DA BANCADA CHATGPT — ENTREGA_026 (06/09/2026), transposta em 06/09/2026
 61655  -- Lote 024..026: a perturbacao de GIBBS realizada no mesmo Hilbert da torre (estado fiel,
 61656  --   normalizado, distinto da orbita modular; resposta quadratica; calor/fonte por normalizacao);
 61657  --   o LIMITE TERMICO: para perfil constante nao tracial a preparacao NAO tem limite em norma
 61658  --   (nao-Cauchy) e o acoplamento da torre e ilimitado; corte com escala escolhida; AFINIDADE:
 61659  --   criterio exato (Cauchy <=> afinidade-limite > 0), estado global no Hilbert original, fiel e
 61660  --   ciclico; perfil gradual (muda em infinitos sitios, ainda fiel). Estatuto [REAL / INPUT / OPEN]:
 61661  --   selecao fisica, area, H3 dinamico, dimensao/assinatura, globalizacao e a classificacao geral
 61662  --   dos estados normais (disjuncao) seguem INPUT/OPEN — a bancada NAO promoveu nao-Cauchy a teorema
 61663  --   geral de disjuncao nem importou Kakutani.
 61664  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100%; manifestos 202/206/220;
 61665  --   3/3 auditores da bancada exit 0; recompilacao INDEPENDENTE 22/22, axiomas no trio; guarda de
 61666  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 61667  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 61668  -- ---------------------------------------------------------------------
 61669  import TGLExt.AffinityProducts
 61670  
 61671  set_option autoImplicit false
 61672  set_option maxHeartbeats 16000000
 61673  namespace ChatgptAudit.Profile026
 61674  open Filter Topology Set TGLExt
 61675  noncomputable section
 61676  
 61677  theorem profile_vectors_cauchy_of_positive (P Q : SiteProfile)
 61678      (hpos : 0<profileAffinityLimit P Q) : CauchySeq (profileVector P Q) := by
 61679    have ht : Tendsto (fun N => 2-2*(profileAffinityLimit P Q/profileAffinity P Q N))
 61680        atTop (𝓝 (0:ℝ)) := by
 61681      convert (tendsto_const_nhds (x := (2:ℝ))).sub
 61682        ((profile_affinity_ratio_tendsto P Q hpos).const_mul 2) using 1
 61683      norm_num
 61684    apply Metric.cauchySeq_iff'.mpr
 61685    intro ε hε
 61686    obtain ⟨L,hL⟩ := eventually_atTop.mp (ht.eventually (gt_mem_nhds (sq_pos_of_pos hε)))
 61687    refine ⟨L,fun N hN => ?_⟩
 61688    have hs := profile_vectors_distance P Q hN
 61689    have hb := div_le_div_of_nonneg_right (profile_affinity_limit_le P Q N)
 61690      (profile_affinity_positive P Q L).le
 61691    have hl := hL L (le_refl L)
 61692    rw [dist_comm,dist_eq_norm]
 61693    nlinarith [norm_nonneg (profileVector P Q L-profileVector P Q N)]
 61694  
 61695  theorem profile_positive_of_vectors_cauchy (P Q : SiteProfile)
 61696      (hc : CauchySeq (profileVector P Q)) : 0<profileAffinityLimit P Q := by
 61697    obtain ⟨L,hL⟩ := Metric.cauchySeq_iff'.mp hc (1:ℝ) zero_lt_one
 61698    have he : ∀ᶠ N in atTop, profileAffinity P Q L/2≤profileAffinity P Q N := by
 61699      filter_upwards [eventually_ge_atTop L] with N hN
 61700      have hd := hL N hN
 61701      rw [dist_comm,dist_eq_norm] at hd
 61702      have hs := profile_vectors_distance P Q hN
 61703      have hr : 1/2<profileAffinity P Q N/profileAffinity P Q L := by
 61704        nlinarith [norm_nonneg (profileVector P Q L-profileVector P Q N)]
 61705      have hb := (lt_div_iff₀ (profile_affinity_positive P Q L)).mp hr
 61706      linarith
 61707    exact lt_of_lt_of_le (half_pos (profile_affinity_positive P Q L))
 61708      (ge_of_tendsto (profile_affinity_tendsto P Q) he)
 61709  
 61710  theorem profile_vectors_cauchy_iff (P Q : SiteProfile) :
 61711      CauchySeq (profileVector P Q) ↔ 0<profileAffinityLimit P Q :=
 61712    ⟨profile_positive_of_vectors_cauchy P Q,profile_vectors_cauchy_of_positive P Q⟩
 61713  
 61714  theorem profile_vectors_limit_iff (P Q : SiteProfile) :
 61715      (∃ v : TowerHilbert P, Tendsto (profileVector P Q) atTop (𝓝 v)) ↔
 61716        0<profileAffinityLimit P Q := by
 61717    constructor
 61718    · rintro ⟨v,hv⟩
 61719      exact profile_positive_of_vectors_cauchy P Q hv.cauchySeq
 61720    · intro hp
 61721      exact cauchySeq_tendsto_of_complete (profile_vectors_cauchy_of_positive P Q hp)
 61722  
 61723  theorem profile_zero_affinity_no_limit (P Q : SiteProfile) (hz : profileAffinityLimit P Q=0)
 61724      (v : TowerHilbert P) : ¬Tendsto (profileVector P Q) atTop (𝓝 v) := by
 61725    intro hv
 61726    have hp := (profile_vectors_limit_iff P Q).mp ⟨v,hv⟩
 61727    rw [hz] at hp
 61728    exact (lt_irrefl 0) hp
 61729  
 61730  theorem profile_summable_has_limit (P Q : SiteProfile)
 61731      (hs : Summable (fun n => 1-siteAffinity P Q n)) :
 61732      ∃ v : TowerHilbert P, Tendsto (profileVector P Q) atTop (𝓝 v) :=
 61733    (profile_vectors_limit_iff P Q).mpr (affinity_loss_summable_positive_limit P Q hs)
 61734  
 61735  #print axioms profile_vectors_cauchy_of_positive
 61736  #print axioms profile_positive_of_vectors_cauchy
 61737  #print axioms profile_vectors_cauchy_iff
 61738  #print axioms profile_vectors_limit_iff
 61739  #print axioms profile_zero_affinity_no_limit
 61740  #print axioms profile_summable_has_limit
 61741  end
 61742  end ChatgptAudit.Profile026
 61743  ''',
 61744      "TGLExt/GlobalProfileControls.lean":
 61745  r'''-- ---------------------------------------------------------------------
 61746  -- PEDRA DA BANCADA CHATGPT — ENTREGA_026 (06/09/2026), transposta em 06/09/2026
 61747  -- Lote 024..026: a perturbacao de GIBBS realizada no mesmo Hilbert da torre (estado fiel,
 61748  --   normalizado, distinto da orbita modular; resposta quadratica; calor/fonte por normalizacao);
 61749  --   o LIMITE TERMICO: para perfil constante nao tracial a preparacao NAO tem limite em norma
 61750  --   (nao-Cauchy) e o acoplamento da torre e ilimitado; corte com escala escolhida; AFINIDADE:
 61751  --   criterio exato (Cauchy <=> afinidade-limite > 0), estado global no Hilbert original, fiel e
 61752  --   ciclico; perfil gradual (muda em infinitos sitios, ainda fiel). Estatuto [REAL / INPUT / OPEN]:
 61753  --   selecao fisica, area, H3 dinamico, dimensao/assinatura, globalizacao e a classificacao geral
 61754  --   dos estados normais (disjuncao) seguem INPUT/OPEN — a bancada NAO promoveu nao-Cauchy a teorema
 61755  --   geral de disjuncao nem importou Kakutani.
 61756  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100%; manifestos 202/206/220;
 61757  --   3/3 auditores da bancada exit 0; recompilacao INDEPENDENTE 22/22, axiomas no trio; guarda de
 61758  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 61759  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 61760  -- ---------------------------------------------------------------------
 61761  import TGLExt.ProfileAffinityBound
 61762  
 61763  set_option autoImplicit false
 61764  set_option maxHeartbeats 16000000
 61765  namespace ChatgptAudit.Profile026
 61766  open Matrix Filter Topology Set TGLExt ChatgptAudit.Thermal024 ChatgptAudit.Thermal025
 61767  noncomputable section
 61768  
 61769  theorem global_profile_vector_cyclic (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 61770      Dense ((fun A : TowerHilbert P →L[ℂ] TowerHilbert P => A (globalProfileVector P Q hpos)) ''
 61771        (theFactorObject P : Set (TowerHilbert P →L[ℂ] TowerHilbert P))) := by
 61772    let S := (fun A : TowerHilbert P →L[ℂ] TowerHilbert P => A (globalProfileVector P Q hpos)) ''
 61773      (theFactorObject P : Set (TowerHilbert P →L[ℂ] TowerHilbert P))
 61774    have hl : range (fun p : TowerPt => towerPi P p.2 (hOmega P)) ⊆ closure S := by
 61775      rintro _ ⟨p,rfl⟩
 61776      have ht := (towerPi P p.2).continuous.continuousAt.tendsto.comp
 61777        (global_profile_inverse_tendsto P Q hpos)
 61778      apply isClosed_closure.mem_of_tendsto ht
 61779      filter_upwards [] with N
 61780      apply subset_closure
 61781      refine ⟨towerPi P p.2*towerPi P (relativeFilter (towerW Q N) (towerW P N)),
 61782        (theFactorObject P).mul_mem (towerPi_mem_factor _) (towerPi_mem_factor _),?_⟩
 61783      rfl
 61784    have hi := closure_minimal hl isClosed_closure
 61785    rw [(towerPi_orbit_dense (P := P)).closure_range] at hi
 61786    intro x
 61787    exact hi (mem_univ x)
 61788  
 61789  def gradualProfile : SiteProfile where
 61790    w n := 1/3+1/(12*((n:ℝ)+1))
 61791    pos n := by positivity
 61792    lt_one n := by
 61793      have hn : (1:ℝ)≤(n:ℝ)+1 := le_add_of_nonneg_left (Nat.cast_nonneg n)
 61794      have hd : (0:ℝ)<12*((n:ℝ)+1) := by positivity
 61795      have hb : 1/(12*((n:ℝ)+1))≤(1/12:ℝ) := by
 61796        apply (div_le_iff₀ hd).mpr
 61797        nlinarith
 61798      linarith
 61799  
 61800  theorem gradual_profile_diff (n : ℕ) :
 61801      gradualProfile.w n-thirdThermalReference.w n=1/(12*((n:ℝ)+1)) := by
 61802    simp only [gradualProfile,thirdThermalReference]
 61803    ring
 61804  
 61805  theorem gradual_profile_changes_every_site (n : ℕ) :
 61806      gradualProfile.w n≠thirdThermalReference.w n := by
 61807    have hp : 0<gradualProfile.w n-thirdThermalReference.w n := by
 61808      rw [gradual_profile_diff]; positivity
 61809    exact ne_of_gt (sub_pos.mp hp)
 61810  
 61811  theorem gradual_profile_square_summable :
 61812      Summable (fun n => (thirdThermalReference.w n-gradualProfile.w n)^2) := by
 61813    have hs : Summable (fun n : ℕ => 1/(n:ℝ)^2) :=
 61814      Real.summable_one_div_nat_pow.mpr (by decide)
 61815    have ht : Summable (fun n : ℕ => 1/((n:ℝ)+1)^2) := by
 61816      simpa only [Nat.cast_add,Nat.cast_one] using (summable_nat_add_iff 1).mpr hs
 61817    apply (ht.mul_left (1/144:ℝ)).congr
 61818    intro n
 61819    dsimp [gradualProfile,thirdThermalReference]
 61820    field_simp
 61821    ring
 61822  
 61823  theorem gradual_profile_diff_not_summable :
 61824      ¬Summable (fun n => gradualProfile.w n-thirdThermalReference.w n) := by
 61825    intro hs
 61826    have ht : Summable (fun n : ℕ => 1/((n:ℝ)+1)) := by
 61827      apply (hs.mul_left 12).congr
 61828      intro n
 61829      rw [gradual_profile_diff]
 61830      field_simp
 61831    have hn : Summable (fun n : ℕ => 1/(n:ℝ)) :=
 61832      (summable_nat_add_iff 1).mp (by simpa only [Nat.cast_add,Nat.cast_one] using ht)
 61833    exact Real.not_summable_one_div_natCast hn
 61834  
 61835  theorem gradual_profile_affinity_positive :
 61836      0<profileAffinityLimit thirdThermalReference gradualProfile := by
 61837    apply profile_square_summable_positive _ _ (9/4)
 61838    · intro n
 61839      exact binary_third_affinity_bound (gradualProfile.w n) (gradualProfile.pos n) (gradualProfile.lt_one n)
 61840    · exact gradual_profile_square_summable
 61841  
 61842  def gradualState : (TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference) → ℂ :=
 61843    globalProfileState thirdThermalReference gradualProfile gradual_profile_affinity_positive
 61844  
 61845  theorem gradual_state_local (L : ℕ) (a : Matrix (chainIdx L) (chainIdx L) ℂ) :
 61846      gradualState (towerPi thirdThermalReference a)=tState gradualProfile L a :=
 61847    global_profile_state_local _ _ _ L a
 61848  
 61849  theorem gradual_state_faithful
 61850      (A : TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference)
 61851      (hA : A∈theFactorObject thirdThermalReference) (hz : gradualState (star A*A)=0) : A=0 :=
 61852    global_profile_state_faithful _ _ _ A hA hz
 61853  
 61854  theorem gradual_state_not_reference : gradualState≠omegaState thirdThermalReference := by
 61855    intro he
 61856    have hh := congrFun he (towerPi thirdThermalReference (N := 0) (Matrix.single 0 0 (1:ℂ)))
 61857    rw [gradual_state_local,omegaState_pi,tState_single_diag,tState_single_diag] at hh
 61858    norm_num [gradualProfile,thirdThermalReference,towerW,siteW] at hh
 61859  
 61860  theorem profile_thermal_preparation (P : SiteProfile) (s : ℝ) (N : ℕ) :
 61861      profileVector P (thermalProfile P s) N=towerGibbsVector P N s := by
 61862    rw [profileVector,thermal_profile_tower_weights]
 61863    rfl
 61864  
 61865  theorem thermal_preparation_limit_iff (P : SiteProfile) (s : ℝ) :
 61866      (∃ v : TowerHilbert P, Tendsto (fun N => towerGibbsVector P N s) atTop (𝓝 v)) ↔
 61867        0<profileAffinityLimit P (thermalProfile P s) := by
 61868    have he : profileVector P (thermalProfile P s)=(fun N => towerGibbsVector P N s) :=
 61869      funext (profile_thermal_preparation P s)
 61870    rw [←he]
 61871    exact profile_vectors_limit_iff P (thermalProfile P s)
 61872  
 61873  theorem profile_affinity_self (P : SiteProfile) (N : ℕ) : profileAffinity P P N=1 :=
 61874    diagonal_affinity_self _ (fun i => (towerW_pos P N i).le) (towerW_sum P N)
 61875  
 61876  theorem profile_affinity_limit_self (P : SiteProfile) : profileAffinityLimit P P=1 := by
 61877    have ht := profile_affinity_tendsto P P
 61878    change Tendsto (fun N => profileAffinity P P N) atTop (𝓝 (profileAffinityLimit P P)) at ht
 61879    simp only [profile_affinity_self] at ht
 61880    exact tendsto_nhds_unique ht tendsto_const_nhds
 61881  
 61882  theorem profile_affinity_stationary (P Q : SiteProfile) (p q : ℝ)
 61883      (hP : ∀ n, P.w n=p) (hQ : ∀ n, Q.w n=q) (N : ℕ) :
 61884      profileAffinity P Q N=(diagonalAffinity (siteW p) (siteW q))^(N+1) := by
 61885    induction N with
 61886    | zero => simp [profileAffinity,towerW,hP,hQ]
 61887    | succ N ih =>
 61888      rw [profile_affinity_succ,ih]
 61889      change _*diagonalAffinity (siteW (P.w (N+1))) (siteW (Q.w (N+1)))=_
 61890      rw [hP,hQ]
 61891      exact (pow_succ _ (N+1)).symm
 61892  
 61893  theorem third_half_site_affinity_lt_one :
 61894      diagonalAffinity (siteW (1/3)) (siteW (1/2))<1 := by
 61895    apply lt_of_le_of_ne
 61896    · exact diagonal_affinity_le_one _ _
 61897        (fun i => (siteW_pos (by norm_num : (0:ℝ)<1/3) (by norm_num) i).le)
 61898        (fun i => (siteW_pos (by norm_num : (0:ℝ)<1/2) (by norm_num) i).le)
 61899        (siteW_sum _) (siteW_sum _)
 61900    · intro he
 61901      have hf := (diagonal_affinity_eq_one_iff _ _
 61902        (fun i => (siteW_pos (by norm_num : (0:ℝ)<1/3) (by norm_num) i).le)
 61903        (fun i => (siteW_pos (by norm_num : (0:ℝ)<1/2) (by norm_num) i).le)
 61904        (siteW_sum _) (siteW_sum _)).mp he
 61905      have hh := congrFun hf 0
 61906      norm_num [siteW] at hh
 61907  
 61908  theorem stationary_changed_affinity_zero :
 61909      profileAffinityLimit thirdThermalReference halfThermalReference=0 := by
 61910    have hp : 0<diagonalAffinity (siteW (1/3)) (siteW (1/2)) :=
 61911      diagonal_affinity_positive _ _ (siteW_pos (by norm_num) (by norm_num))
 61912        (siteW_pos (by norm_num) (by norm_num))
 61913    have ht := (tendsto_pow_atTop_nhds_zero_of_lt_one hp.le third_half_site_affinity_lt_one).comp
 61914      (tendsto_add_atTop_nat 1)
 61915    have hc : Tendsto (profileAffinity thirdThermalReference halfThermalReference) atTop (𝓝 0) := by
 61916      change Tendsto (fun N => profileAffinity thirdThermalReference halfThermalReference N) atTop (𝓝 0)
 61917      simpa only [Function.comp_def,profile_affinity_stationary thirdThermalReference halfThermalReference
 61918        (1/3) (1/2) (fun _ => rfl) (fun _ => rfl)] using ht
 61919    exact tendsto_nhds_unique (profile_affinity_tendsto _ _) hc
 61920  
 61921  theorem stationary_changed_no_preparation_limit (v : TowerHilbert thirdThermalReference) :
 61922      ¬Tendsto (profileVector thirdThermalReference halfThermalReference) atTop (𝓝 v) :=
 61923    profile_zero_affinity_no_limit _ _ stationary_changed_affinity_zero v
 61924  
 61925  #print axioms global_profile_vector_cyclic
 61926  #print axioms gradualProfile
 61927  #print axioms gradual_profile_diff
 61928  #print axioms gradual_profile_changes_every_site
 61929  #print axioms gradual_profile_square_summable
 61930  #print axioms gradual_profile_diff_not_summable
 61931  #print axioms gradual_profile_affinity_positive
 61932  #print axioms gradual_state_local
 61933  #print axioms gradual_state_faithful
 61934  #print axioms gradual_state_not_reference
 61935  #print axioms profile_thermal_preparation
 61936  #print axioms thermal_preparation_limit_iff
 61937  #print axioms profile_affinity_self
 61938  #print axioms profile_affinity_limit_self
 61939  #print axioms profile_affinity_stationary
 61940  #print axioms third_half_site_affinity_lt_one
 61941  #print axioms stationary_changed_affinity_zero
 61942  #print axioms stationary_changed_no_preparation_limit
 61943  end
 61944  end ChatgptAudit.Profile026
 61945  ''',
 61946      "TGLExt/GlobalProfileFaithfulness.lean":
 61947  r'''-- ---------------------------------------------------------------------
 61948  -- PEDRA DA BANCADA CHATGPT — ENTREGA_026 (06/09/2026), transposta em 06/09/2026
 61949  -- Lote 024..026: a perturbacao de GIBBS realizada no mesmo Hilbert da torre (estado fiel,
 61950  --   normalizado, distinto da orbita modular; resposta quadratica; calor/fonte por normalizacao);
 61951  --   o LIMITE TERMICO: para perfil constante nao tracial a preparacao NAO tem limite em norma
 61952  --   (nao-Cauchy) e o acoplamento da torre e ilimitado; corte com escala escolhida; AFINIDADE:
 61953  --   criterio exato (Cauchy <=> afinidade-limite > 0), estado global no Hilbert original, fiel e
 61954  --   ciclico; perfil gradual (muda em infinitos sitios, ainda fiel). Estatuto [REAL / INPUT / OPEN]:
 61955  --   selecao fisica, area, H3 dinamico, dimensao/assinatura, globalizacao e a classificacao geral
 61956  --   dos estados normais (disjuncao) seguem INPUT/OPEN — a bancada NAO promoveu nao-Cauchy a teorema
 61957  --   geral de disjuncao nem importou Kakutani.
 61958  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100%; manifestos 202/206/220;
 61959  --   3/3 auditores da bancada exit 0; recompilacao INDEPENDENTE 22/22, axiomas no trio; guarda de
 61960  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 61961  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 61962  -- ---------------------------------------------------------------------
 61963  import TGLExt.GlobalProfileState
 61964  
 61965  set_option autoImplicit false
 61966  set_option maxHeartbeats 16000000
 61967  namespace ChatgptAudit.Profile026
 61968  open Matrix Filter Topology Set TGLExt ChatgptAudit.Thermal025
 61969  noncomputable section
 61970  
 61971  theorem push_diagonal_exists {L N : ℕ} (hLN : L≤N) (f : chainIdx L → ℂ) :
 61972      ∃ g : chainIdx N → ℂ, tPush hLN (Matrix.diagonal f)=Matrix.diagonal g := by
 61973    induction N, hLN using Nat.le_induction with
 61974    | base => exact ⟨f,tPush_self _ _⟩
 61975    | succ N h ih =>
 61976      obtain ⟨g,hg⟩ := ih
 61977      refine ⟨fun x => g x.1,?_⟩
 61978      rw [tPush_succ h (Nat.le_succ_of_le h),hg,tower_step_diagonal]
 61979  
 61980  theorem pushed_relative_commute (P Q : SiteProfile) {L N : ℕ} (hLN : L≤N) :
 61981      tPush hLN (relativeFilter (towerW Q L) (towerW P L))*
 61982        relativeFilter (towerW P N) (towerW Q N)=
 61983      relativeFilter (towerW P N) (towerW Q N)*
 61984        tPush hLN (relativeFilter (towerW Q L) (towerW P L)) := by
 61985    obtain ⟨g,hg⟩ := push_diagonal_exists hLN (fun i => (Real.sqrt (towerW P L i/towerW Q L i):ℂ))
 61986    change tPush hLN (Matrix.diagonal _)*Matrix.diagonal _=
 61987      Matrix.diagonal _*tPush hLN (Matrix.diagonal _)
 61988    rw [hg,Matrix.diagonal_mul_diagonal,Matrix.diagonal_mul_diagonal]
 61989    congr 1
 61990    funext i
 61991    exact mul_comm _ _
 61992  
 61993  theorem profile_relative_right_left (P Q : SiteProfile) {L N : ℕ} (hLN : L≤N) :
 61994      rTowerPi P (relativeFilter (towerW Q L) (towerW P L)) (profileVector P Q N)=
 61995        towerPi P (relativeFilter (towerW Q L) (towerW P L)) (profileVector P Q N) := by
 61996    have hr :
 61997        rTowerPi P (relativeFilter (towerW Q L) (towerW P L)) (profileVector P Q N)=
 61998          towerPi P (relativeFilter (towerW P N) (towerW Q N)*
 61999            tPush hLN (relativeFilter (towerW Q L) (towerW P L))) (hOmega P) := by
 62000      rw [profileVector,towerPi_omega,rTowerPi_coe,rmulPre_tof_at hLN (le_refl N),tPush_self,
 62001        towerPi_omega]
 62002    have hl :
 62003        towerPi P (relativeFilter (towerW Q L) (towerW P L)) (profileVector P Q N)=
 62004          towerPi P (tPush hLN (relativeFilter (towerW Q L) (towerW P L))*
 62005            relativeFilter (towerW P N) (towerW Q N)) (hOmega P) := by
 62006      rw [profileVector,←towerPi_compat hLN (relativeFilter (towerW Q L) (towerW P L)),
 62007        ←mul_apply_eq_comp,←towerPi_mul]
 62008    rw [hr,hl,pushed_relative_commute P Q hLN]
 62009  
 62010  theorem global_profile_right_left (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) (L : ℕ) :
 62011      rTowerPi P (relativeFilter (towerW Q L) (towerW P L)) (globalProfileVector P Q hpos)=
 62012        towerPi P (relativeFilter (towerW Q L) (towerW P L)) (globalProfileVector P Q hpos) := by
 62013    have ht := global_profile_vector_tendsto P Q hpos
 62014    have hr := (rTowerPi P (relativeFilter (towerW Q L) (towerW P L))).continuous.continuousAt.tendsto.comp ht
 62015    have hl := (towerPi P (relativeFilter (towerW Q L) (towerW P L))).continuous.continuousAt.tendsto.comp ht
 62016    have he :
 62017        (fun N => rTowerPi P (relativeFilter (towerW Q L) (towerW P L)) (profileVector P Q N))
 62018          =ᶠ[atTop]
 62019        (fun N => towerPi P (relativeFilter (towerW Q L) (towerW P L)) (profileVector P Q N)) := by
 62020      filter_upwards [eventually_ge_atTop L] with N hN
 62021      exact profile_relative_right_left P Q hN
 62022    exact tendsto_nhds_unique hr (hl.congr' he.symm)
 62023  
 62024  theorem global_profile_inverse_overlap (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) (L : ℕ) :
 62025      inner ℂ (hOmega P)
 62026        (towerPi P (relativeFilter (towerW Q L) (towerW P L)) (globalProfileVector P Q hpos))=
 62027          ((profileAffinityLimit P Q/profileAffinity P Q L:ℝ):ℂ) := by
 62028    have ht := global_profile_vector_tendsto P Q hpos
 62029    have hi := (tendsto_const_nhds (x := hOmega P)).inner (𝕜 := ℂ)
 62030      ((towerPi P (relativeFilter (towerW Q L) (towerW P L))).continuous.continuousAt.tendsto.comp ht)
 62031    have hc : Tendsto (fun N => ((profileAffinity P Q N/profileAffinity P Q L:ℝ):ℂ))
 62032        atTop (𝓝 ((profileAffinityLimit P Q/profileAffinity P Q L:ℝ):ℂ)) := by
 62033      exact (Complex.continuous_ofReal.tendsto _).comp
 62034        ((profile_affinity_tendsto P Q).div_const (profileAffinity P Q L))
 62035    have he :
 62036        (fun N => inner ℂ (hOmega P)
 62037          (towerPi P (relativeFilter (towerW Q L) (towerW P L)) (profileVector P Q N)))
 62038          =ᶠ[atTop] (fun N => ((profileAffinity P Q N/profileAffinity P Q L:ℝ):ℂ)) := by
 62039      filter_upwards [eventually_ge_atTop L] with N hN
 62040      exact profile_inverse_overlap P Q hN
 62041    exact tendsto_nhds_unique hi (hc.congr' he.symm)
 62042  
 62043  theorem global_profile_inverse_distance (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) (L : ℕ) :
 62044      ‖hOmega P-towerPi P (relativeFilter (towerW Q L) (towerW P L))
 62045        (globalProfileVector P Q hpos)‖^2=2-2*(profileAffinityLimit P Q/profileAffinity P Q L) := by
 62046    rw [norm_sub_sq (𝕜 := ℂ),hOmega_norm,global_profile_inverse_norm,global_profile_inverse_overlap]
 62047    change (1:ℝ)^2-2*(profileAffinityLimit P Q/profileAffinity P Q L)+1^2=_
 62048    ring
 62049  
 62050  theorem global_profile_inverse_tendsto (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 62051      Tendsto (fun L => towerPi P (relativeFilter (towerW Q L) (towerW P L))
 62052        (globalProfileVector P Q hpos)) atTop (𝓝 (hOmega P)) := by
 62053    have ht : Tendsto (fun L => ‖hOmega P-
 62054        towerPi P (relativeFilter (towerW Q L) (towerW P L)) (globalProfileVector P Q hpos)‖^2)
 62055        atTop (𝓝 (0:ℝ)) := by
 62056      simp only [global_profile_inverse_distance]
 62057      convert (tendsto_const_nhds (x := (2:ℝ))).sub
 62058        ((profile_affinity_ratio_tendsto P Q hpos).const_mul 2) using 1
 62059      norm_num
 62060    apply tendsto_iff_norm_sub_tendsto_zero.mpr
 62061    simpa only [Real.sqrt_sq_eq_abs,abs_norm,Real.sqrt_zero,norm_sub_rev] using ht.sqrt
 62062  
 62063  theorem global_profile_vector_separating (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 62064      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A∈theFactorObject P)
 62065      (hz : A (globalProfileVector P Q hpos)=0) : A=0 := by
 62066    have he : ∀ L, A (towerPi P (relativeFilter (towerW Q L) (towerW P L))
 62067        (globalProfileVector P Q hpos))=0 := by
 62068      intro L
 62069      rw [←global_profile_right_left]
 62070      have hc := congrArg (fun T : TowerHilbert P →L[ℂ] TowerHilbert P =>
 62071        T (globalProfileVector P Q hpos))
 62072        (factor_comm_rTowerPi hA (relativeFilter (towerW Q L) (towerW P L)))
 62073      simpa only [mul_apply_eq_comp,hz,map_zero] using hc
 62074    have ht := A.continuous.continuousAt.tendsto.comp (global_profile_inverse_tendsto P Q hpos)
 62075    have hzero : Tendsto (fun _L : ℕ => (0:TowerHilbert P)) atTop (𝓝 (A (hOmega P))) := by
 62076      simpa only [Function.comp_def,he] using ht
 62077    exact factor_omega_separating hA (tendsto_nhds_unique hzero tendsto_const_nhds)
 62078  
 62079  theorem global_profile_state_faithful (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 62080      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A∈theFactorObject P)
 62081      (hz : globalProfileState P Q hpos (star A*A)=0) : A=0 := by
 62082    rw [global_profile_square_value] at hz
 62083    exact global_profile_vector_separating P Q hpos A hA (inner_self_eq_zero.mp hz)
 62084  
 62085  #print axioms push_diagonal_exists
 62086  #print axioms pushed_relative_commute
 62087  #print axioms profile_relative_right_left
 62088  #print axioms global_profile_right_left
 62089  #print axioms global_profile_inverse_overlap
 62090  #print axioms global_profile_inverse_distance
 62091  #print axioms global_profile_inverse_tendsto
 62092  #print axioms global_profile_vector_separating
 62093  #print axioms global_profile_state_faithful
 62094  end
 62095  end ChatgptAudit.Profile026
 62096  ''',
 62097      "TGLExt/GlobalProfileState.lean":
 62098  r'''-- ---------------------------------------------------------------------
 62099  -- PEDRA DA BANCADA CHATGPT — ENTREGA_026 (06/09/2026), transposta em 06/09/2026
 62100  -- Lote 024..026: a perturbacao de GIBBS realizada no mesmo Hilbert da torre (estado fiel,
 62101  --   normalizado, distinto da orbita modular; resposta quadratica; calor/fonte por normalizacao);
 62102  --   o LIMITE TERMICO: para perfil constante nao tracial a preparacao NAO tem limite em norma
 62103  --   (nao-Cauchy) e o acoplamento da torre e ilimitado; corte com escala escolhida; AFINIDADE:
 62104  --   criterio exato (Cauchy <=> afinidade-limite > 0), estado global no Hilbert original, fiel e
 62105  --   ciclico; perfil gradual (muda em infinitos sitios, ainda fiel). Estatuto [REAL / INPUT / OPEN]:
 62106  --   selecao fisica, area, H3 dinamico, dimensao/assinatura, globalizacao e a classificacao geral
 62107  --   dos estados normais (disjuncao) seguem INPUT/OPEN — a bancada NAO promoveu nao-Cauchy a teorema
 62108  --   geral de disjuncao nem importou Kakutani.
 62109  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100%; manifestos 202/206/220;
 62110  --   3/3 auditores da bancada exit 0; recompilacao INDEPENDENTE 22/22, axiomas no trio; guarda de
 62111  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 62112  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 62113  -- ---------------------------------------------------------------------
 62114  import TGLExt.AffinityVectorCriterion
 62115  
 62116  set_option autoImplicit false
 62117  set_option maxHeartbeats 16000000
 62118  namespace ChatgptAudit.Profile026
 62119  open Matrix Filter Topology Set TGLExt
 62120  open scoped ComplexOrder
 62121  noncomputable section
 62122  
 62123  def globalProfileVector (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) : TowerHilbert P :=
 62124    Classical.choose ((profile_vectors_limit_iff P Q).mpr hpos)
 62125  
 62126  def globalProfileState (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 62127      (A : TowerHilbert P →L[ℂ] TowerHilbert P) : ℂ :=
 62128    inner ℂ (globalProfileVector P Q hpos) (A (globalProfileVector P Q hpos))
 62129  
 62130  theorem global_profile_vector_tendsto (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 62131      Tendsto (profileVector P Q) atTop (𝓝 (globalProfileVector P Q hpos)) :=
 62132    Classical.choose_spec ((profile_vectors_limit_iff P Q).mpr hpos)
 62133  
 62134  theorem global_profile_vector_norm (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 62135      ‖globalProfileVector P Q hpos‖=1 := by
 62136    have ht : Tendsto (fun _N : ℕ => (1:ℝ)) atTop (𝓝 ‖globalProfileVector P Q hpos‖) := by
 62137      simpa only [profile_vector_norm] using (global_profile_vector_tendsto P Q hpos).norm
 62138    exact tendsto_nhds_unique ht tendsto_const_nhds
 62139  
 62140  theorem global_profile_state_limit (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 62141      (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 62142      Tendsto (fun N => profileState P Q N A) atTop (𝓝 (globalProfileState P Q hpos A)) := by
 62143    have ht := global_profile_vector_tendsto P Q hpos
 62144    exact ht.inner (𝕜 := ℂ) (A.continuous.continuousAt.tendsto.comp ht)
 62145  
 62146  theorem global_profile_state_local (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 62147      (L : ℕ) (a : Matrix (chainIdx L) (chainIdx L) ℂ) :
 62148      globalProfileState P Q hpos (towerPi P a)=tState Q L a := by
 62149    have he : (fun N => profileState P Q N (towerPi P a)) =ᶠ[atTop] fun _ => tState Q L a := by
 62150      filter_upwards [eventually_ge_atTop L] with N hN
 62151      exact profile_state_marginal P Q hN a
 62152    exact tendsto_nhds_unique (global_profile_state_limit P Q hpos (towerPi P a))
 62153      (tendsto_const_nhds.congr' he.symm)
 62154  
 62155  theorem global_profile_state_one (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 62156      globalProfileState P Q hpos 1=1 := by
 62157    rw [←towerPi_one (P := P) 0,global_profile_state_local,tState_one]
 62158  
 62159  theorem global_profile_state_add (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 62160      (A B : TowerHilbert P →L[ℂ] TowerHilbert P) :
 62161      globalProfileState P Q hpos (A+B)=
 62162        globalProfileState P Q hpos A+globalProfileState P Q hpos B := by
 62163    simp [globalProfileState,inner_add_right]
 62164  
 62165  theorem global_profile_state_smul (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 62166      (c : ℂ) (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 62167      globalProfileState P Q hpos (c • A)=c*globalProfileState P Q hpos A := by
 62168    simp [globalProfileState,inner_smul_right]
 62169  
 62170  theorem global_profile_square_value (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 62171      (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 62172      globalProfileState P Q hpos (star A*A)=
 62173        inner ℂ (A (globalProfileVector P Q hpos)) (A (globalProfileVector P Q hpos)) := by
 62174    change inner ℂ (globalProfileVector P Q hpos)
 62175      (ContinuousLinearMap.adjoint A (A (globalProfileVector P Q hpos)))=_
 62176    rw [ContinuousLinearMap.adjoint_inner_right]
 62177  
 62178  theorem global_profile_state_positive (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 62179      (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 62180      0≤globalProfileState P Q hpos (star A*A) := by
 62181    rw [global_profile_square_value,inner_self_eq_norm_sq_to_K]
 62182    positivity
 62183  
 62184  theorem global_profile_state_seqWOT (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 62185      SeqWOTContinuous (theFactorObject P) (globalProfileState P Q hpos) := by
 62186    intro T Tinf C _ _ _ hWOT
 62187    exact hWOT (globalProfileVector P Q hpos) (globalProfileVector P Q hpos)
 62188  
 62189  theorem global_profile_inverse_norm (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 62190      (L : ℕ) :
 62191      ‖towerPi P (relativeFilter (towerW Q L) (towerW P L)) (globalProfileVector P Q hpos)‖=1 := by
 62192    have hh := global_profile_square_value P Q hpos
 62193      (towerPi P (relativeFilter (towerW Q L) (towerW P L)))
 62194    have hv : globalProfileState P Q hpos
 62195        (star (towerPi P (relativeFilter (towerW Q L) (towerW P L)))*
 62196          towerPi P (relativeFilter (towerW Q L) (towerW P L)))=1 := by
 62197      change globalProfileState P Q hpos
 62198        (ContinuousLinearMap.adjoint (towerPi P _)*towerPi P _)=1
 62199      rw [←towerPi_star,relative_filter_self_adjoint,←towerPi_mul,global_profile_state_local,
 62200        profile_filter_square_state]
 62201    have hn : ‖towerPi P (relativeFilter (towerW Q L) (towerW P L)) (globalProfileVector P Q hpos)‖^2=1 := by
 62202      rw [norm_sq_eq_re_inner (𝕜 := ℂ),←hh,hv]; rfl
 62203    nlinarith [norm_nonneg (towerPi P (relativeFilter (towerW Q L) (towerW P L))
 62204      (globalProfileVector P Q hpos))]
 62205  
 62206  #print axioms globalProfileVector
 62207  #print axioms global_profile_vector_tendsto
 62208  #print axioms global_profile_vector_norm
 62209  #print axioms global_profile_state_limit
 62210  #print axioms global_profile_state_local
 62211  #print axioms global_profile_state_one
 62212  #print axioms global_profile_state_add
 62213  #print axioms global_profile_state_smul
 62214  #print axioms global_profile_square_value
 62215  #print axioms global_profile_state_positive
 62216  #print axioms global_profile_state_seqWOT
 62217  #print axioms global_profile_inverse_norm
 62218  end
 62219  end ChatgptAudit.Profile026
 62220  ''',
 62221      "TGLExt/ProfileAffinityBound.lean":
 62222  r'''-- ---------------------------------------------------------------------
 62223  -- PEDRA DA BANCADA CHATGPT — ENTREGA_026 (06/09/2026), transposta em 06/09/2026
 62224  -- Lote 024..026: a perturbacao de GIBBS realizada no mesmo Hilbert da torre (estado fiel,
 62225  --   normalizado, distinto da orbita modular; resposta quadratica; calor/fonte por normalizacao);
 62226  --   o LIMITE TERMICO: para perfil constante nao tracial a preparacao NAO tem limite em norma
 62227  --   (nao-Cauchy) e o acoplamento da torre e ilimitado; corte com escala escolhida; AFINIDADE:
 62228  --   criterio exato (Cauchy <=> afinidade-limite > 0), estado global no Hilbert original, fiel e
 62229  --   ciclico; perfil gradual (muda em infinitos sitios, ainda fiel). Estatuto [REAL / INPUT / OPEN]:
 62230  --   selecao fisica, area, H3 dinamico, dimensao/assinatura, globalizacao e a classificacao geral
 62231  --   dos estados normais (disjuncao) seguem INPUT/OPEN — a bancada NAO promoveu nao-Cauchy a teorema
 62232  --   geral de disjuncao nem importou Kakutani.
 62233  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100%; manifestos 202/206/220;
 62234  --   3/3 auditores da bancada exit 0; recompilacao INDEPENDENTE 22/22, axiomas no trio; guarda de
 62235  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 62236  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 62237  -- ---------------------------------------------------------------------
 62238  import TGLExt.GlobalProfileFaithfulness
 62239  import Mathlib.Analysis.PSeries
 62240  
 62241  set_option autoImplicit false
 62242  set_option maxHeartbeats 16000000
 62243  namespace ChatgptAudit.Profile026
 62244  open Matrix Filter Topology Set TGLExt ChatgptAudit.Thermal025
 62245  noncomputable section
 62246  
 62247  theorem sqrt_difference_square_bound (p q : ℝ) (hp : 0<p) (hq : 0≤q) :
 62248      (Real.sqrt p-Real.sqrt q)^2≤(p-q)^2/p := by
 62249    have he : (Real.sqrt p-Real.sqrt q)^2*(Real.sqrt p+Real.sqrt q)^2=(p-q)^2 := by
 62250      calc
 62251        _=((Real.sqrt p)^2-(Real.sqrt q)^2)^2 := by ring
 62252        _=_ := by rw [Real.sq_sqrt hp.le,Real.sq_sqrt hq]
 62253    have hb : p≤(Real.sqrt p+Real.sqrt q)^2 := by
 62254      nlinarith [Real.sq_sqrt hp.le,Real.sq_sqrt hq,
 62255        mul_nonneg (Real.sqrt_nonneg p) (Real.sqrt_nonneg q)]
 62256    apply (le_div_iff₀ hp).mpr
 62257    calc
 62258      _≤(Real.sqrt p-Real.sqrt q)^2*(Real.sqrt p+Real.sqrt q)^2 :=
 62259        mul_le_mul_of_nonneg_left hb (sq_nonneg _)
 62260      _=_ := he
 62261  
 62262  theorem binary_affinity_quadratic_bound (p q : ℝ) (hp0 : 0<p) (hp1 : p<1)
 62263      (hq0 : 0<q) (hq1 : q<1) :
 62264      1-diagonalAffinity (siteW p) (siteW q)≤
 62265        (p-q)^2*(1/(2*p)+1/(2*(1-p))) := by
 62266    have h0 := sqrt_difference_square_bound p q hp0 hq0.le
 62267    have h1 := sqrt_difference_square_bound (1-p) (1-q) (by linarith) (by linarith)
 62268    rw [show (1-p-(1-q))^2=(p-q)^2 by ring] at h1
 62269    have hh := hellinger_sum_identity (siteW p) (siteW q)
 62270      (fun i => (siteW_pos hp0 hp1 i).le) (fun i => (siteW_pos hq0 hq1 i).le)
 62271      (siteW_sum p) (siteW_sum q)
 62272    simp only [Fin.sum_univ_two,siteW,Fin.reduceEq,if_true,if_false] at hh
 62273    calc
 62274      1-diagonalAffinity (siteW p) (siteW q)=
 62275        ((Real.sqrt p-Real.sqrt q)^2+(Real.sqrt (1-p)-Real.sqrt (1-q))^2)/2 := by linarith
 62276      _≤((p-q)^2/p+(p-q)^2/(1-p))/2 :=
 62277        div_le_div_of_nonneg_right (add_le_add h0 h1) (by norm_num)
 62278      _=_ := by field_simp
 62279  
 62280  theorem binary_third_affinity_bound (q : ℝ) (hq0 : 0<q) (hq1 : q<1) :
 62281      1-diagonalAffinity (siteW (1/3)) (siteW q)≤(9/4)*(1/3-q)^2 := by
 62282    have hh := binary_affinity_quadratic_bound (1/3) q (by norm_num) (by norm_num) hq0 hq1
 62283    norm_num at hh
 62284    nlinarith only [hh]
 62285  
 62286  theorem profile_weighted_square_summable_positive (P Q : SiteProfile)
 62287      (hs : Summable (fun n => (P.w n-Q.w n)^2*(1/(2*P.w n)+1/(2*(1-P.w n))))) :
 62288      0<profileAffinityLimit P Q := by
 62289    apply affinity_loss_summable_positive_limit P Q
 62290    apply Summable.of_nonneg_of_le (fun n => sub_nonneg.mpr (site_affinity_le_one P Q n)) _ hs
 62291    intro n
 62292    exact binary_affinity_quadratic_bound _ _ (P.pos n) (P.lt_one n) (Q.pos n) (Q.lt_one n)
 62293  
 62294  theorem profile_square_summable_positive (P Q : SiteProfile) (c : ℝ)
 62295      (hb : ∀ n, 1-siteAffinity P Q n≤c*(P.w n-Q.w n)^2)
 62296      (hs : Summable (fun n => (P.w n-Q.w n)^2)) :
 62297      0<profileAffinityLimit P Q := by
 62298    apply affinity_loss_summable_positive_limit P Q
 62299    exact Summable.of_nonneg_of_le (fun n => sub_nonneg.mpr (site_affinity_le_one P Q n))
 62300      hb (hs.mul_left c)
 62301  
 62302  #print axioms sqrt_difference_square_bound
 62303  #print axioms binary_affinity_quadratic_bound
 62304  #print axioms binary_third_affinity_bound
 62305  #print axioms profile_weighted_square_summable_positive
 62306  #print axioms profile_square_summable_positive
 62307  end
 62308  end ChatgptAudit.Profile026
 62309  ''',
 62310      "TGLExt/ProfileOverlapFactorization.lean":
 62311  r'''-- ---------------------------------------------------------------------
 62312  -- PEDRA DA BANCADA CHATGPT — ENTREGA_026 (06/09/2026), transposta em 06/09/2026
 62313  -- Lote 024..026: a perturbacao de GIBBS realizada no mesmo Hilbert da torre (estado fiel,
 62314  --   normalizado, distinto da orbita modular; resposta quadratica; calor/fonte por normalizacao);
 62315  --   o LIMITE TERMICO: para perfil constante nao tracial a preparacao NAO tem limite em norma
 62316  --   (nao-Cauchy) e o acoplamento da torre e ilimitado; corte com escala escolhida; AFINIDADE:
 62317  --   criterio exato (Cauchy <=> afinidade-limite > 0), estado global no Hilbert original, fiel e
 62318  --   ciclico; perfil gradual (muda em infinitos sitios, ainda fiel). Estatuto [REAL / INPUT / OPEN]:
 62319  --   selecao fisica, area, H3 dinamico, dimensao/assinatura, globalizacao e a classificacao geral
 62320  --   dos estados normais (disjuncao) seguem INPUT/OPEN — a bancada NAO promoveu nao-Cauchy a teorema
 62321  --   geral de disjuncao nem importou Kakutani.
 62322  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100%; manifestos 202/206/220;
 62323  --   3/3 auditores da bancada exit 0; recompilacao INDEPENDENTE 22/22, axiomas no trio; guarda de
 62324  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 62325  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 62326  -- ---------------------------------------------------------------------
 62327  import TGLExt.RelativeProfilePreparation
 62328  
 62329  set_option autoImplicit false
 62330  set_option maxHeartbeats 16000000
 62331  namespace ChatgptAudit.Profile026
 62332  open Matrix Filter Topology Set TGLExt ChatgptAudit.Thermal024 ChatgptAudit.Thermal025
 62333  open scoped ComplexOrder Kronecker
 62334  noncomputable section
 62335  
 62336  def siteAffinity (P Q : SiteProfile) (n : ℕ) : ℝ :=
 62337    diagonalAffinity (siteW (P.w n)) (siteW (Q.w n))
 62338  def profileAffinity (P Q : SiteProfile) (N : ℕ) : ℝ :=
 62339    diagonalAffinity (towerW P N) (towerW Q N)
 62340  
 62341  theorem site_affinity_positive (P Q : SiteProfile) (n : ℕ) : 0<siteAffinity P Q n :=
 62342    diagonal_affinity_positive _ _ (siteW_pos (P.pos n) (P.lt_one n))
 62343      (siteW_pos (Q.pos n) (Q.lt_one n))
 62344  
 62345  theorem site_affinity_le_one (P Q : SiteProfile) (n : ℕ) : siteAffinity P Q n≤1 :=
 62346    diagonal_affinity_le_one _ _ (fun i => (siteW_pos (P.pos n) (P.lt_one n) i).le)
 62347      (fun i => (siteW_pos (Q.pos n) (Q.lt_one n) i).le) (siteW_sum _) (siteW_sum _)
 62348  
 62349  theorem profile_affinity_positive (P Q : SiteProfile) (N : ℕ) : 0<profileAffinity P Q N :=
 62350    diagonal_affinity_positive _ _ (towerW_pos P N) (towerW_pos Q N)
 62351  
 62352  theorem profile_affinity_le_one (P Q : SiteProfile) (N : ℕ) : profileAffinity P Q N≤1 :=
 62353    diagonal_affinity_le_one _ _ (fun i => (towerW_pos P N i).le)
 62354      (fun i => (towerW_pos Q N i).le) (towerW_sum P N) (towerW_sum Q N)
 62355  
 62356  theorem profile_affinity_succ (P Q : SiteProfile) (N : ℕ) :
 62357      profileAffinity P Q (N+1)=profileAffinity P Q N*siteAffinity P Q (N+1) :=
 62358    diagonal_affinity_product _ _ _ _ (fun i => (towerW_pos P N i).le)
 62359      (fun i => (towerW_pos Q N i).le)
 62360  
 62361  theorem profile_affinity_product (P Q : SiteProfile) (N : ℕ) :
 62362      profileAffinity P Q N=∏ n ∈ Finset.range (N+1), siteAffinity P Q n := by
 62363    induction N with
 62364    | zero => simp [profileAffinity,siteAffinity,towerW]
 62365    | succ N ih => rw [profile_affinity_succ,Finset.prod_range_succ,ih]
 62366  
 62367  theorem relative_trace {ι : Type} [Fintype ι] [DecidableEq ι]
 62368      (p q : ι → ℝ) (hp : ∀ i, 0<p i) (hq : ∀ i, 0≤q i) :
 62369      (∑ i, (p i:ℂ)*(relativeFilter p q) i i)=(diagonalAffinity p q:ℂ) := by
 62370    simp only [relativeFilter,Matrix.diagonal_apply_eq,←Complex.ofReal_mul,
 62371      weighted_sqrt_ratio _ _ (hp _) (hq _),←Complex.ofReal_sum,diagonalAffinity]
 62372  
 62373  theorem profile_filter_step (P Q : SiteProfile) (N : ℕ) :
 62374      relativeFilter (towerW P (N+1)) (towerW Q (N+1))=
 62375        (relativeFilter (towerW P N) (towerW Q N)) ⊗ₖ
 62376          (relativeFilter (siteW (P.w (N+1))) (siteW (Q.w (N+1)))) :=
 62377    relative_filter_product _ _ _ _ (towerW_pos P N) (fun i => (towerW_pos Q N i).le)
 62378  
 62379  theorem profile_trace_step (P Q : SiteProfile) (N : ℕ)
 62380      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 62381      tState P (N+1) (towerStep a*relativeFilter (towerW P (N+1)) (towerW Q (N+1)))=
 62382        tState P N (a*relativeFilter (towerW P N) (towerW Q N))*(siteAffinity P Q (N+1):ℂ) := by
 62383    rw [profile_filter_step]
 62384    unfold towerStep
 62385    rw [←Matrix.mul_kronecker_mul,one_mul,tState_kron_split,
 62386      relative_trace _ _ (siteW_pos (P.pos _) (P.lt_one _))
 62387        (fun i => (siteW_pos (Q.pos _) (Q.lt_one _) i).le)]
 62388    rfl
 62389  
 62390  theorem profile_trace_push (P Q : SiteProfile) {L N : ℕ} (hLN : L≤N)
 62391      (a : Matrix (chainIdx L) (chainIdx L) ℂ) :
 62392      tState P N (tPush hLN a*relativeFilter (towerW P N) (towerW Q N))=
 62393        tState P L (a*relativeFilter (towerW P L) (towerW Q L))*
 62394          ((profileAffinity P Q N/profileAffinity P Q L:ℝ):ℂ) := by
 62395    induction N, hLN using Nat.le_induction with
 62396    | base =>
 62397      rw [tPush_self,div_self (ne_of_gt (profile_affinity_positive P Q L)),Complex.ofReal_one,mul_one]
 62398    | succ N h ih =>
 62399      rw [tPush_succ h (Nat.le_succ_of_le h),profile_trace_step,ih,profile_affinity_succ]
 62400      push_cast
 62401      ring
 62402  
 62403  theorem profile_filter_square_state (P Q : SiteProfile) (N : ℕ) :
 62404      tState P N (relativeFilter (towerW P N) (towerW Q N)*
 62405        relativeFilter (towerW P N) (towerW Q N))=1 := by
 62406    have h := relative_filter_local_state (towerW P N) (towerW Q N) (towerW_pos P N)
 62407      (fun i => (towerW_pos Q N i).le) 1
 62408    simpa only [relative_filter_self_adjoint,mul_one,tState,Matrix.one_apply_eq,
 62409      ←Complex.ofReal_sum,towerW_sum,Complex.ofReal_one] using h
 62410  
 62411  theorem profile_vectors_overlap (P Q : SiteProfile) {L N : ℕ} (hLN : L≤N) :
 62412      inner ℂ (profileVector P Q L) (profileVector P Q N)=
 62413        ((profileAffinity P Q N/profileAffinity P Q L:ℝ):ℂ) := by
 62414    unfold profileVector
 62415    rw [tower_local_vectors_inner P hLN,tInner,←tPush_star,relative_filter_self_adjoint,
 62416      profile_trace_push,profile_filter_square_state,one_mul]
 62417  
 62418  theorem profile_vectors_distance (P Q : SiteProfile) {L N : ℕ} (hLN : L≤N) :
 62419      ‖profileVector P Q L-profileVector P Q N‖^2=
 62420        2-2*(profileAffinity P Q N/profileAffinity P Q L) := by
 62421    rw [norm_sub_sq (𝕜 := ℂ),profile_vector_norm,profile_vector_norm,profile_vectors_overlap P Q hLN]
 62422    change (1:ℝ)^2-2*(profileAffinity P Q N/profileAffinity P Q L)+1^2=_
 62423    ring
 62424  
 62425  theorem profile_inverse_overlap (P Q : SiteProfile) {L N : ℕ} (hLN : L≤N) :
 62426      inner ℂ (hOmega P)
 62427        (towerPi P (relativeFilter (towerW Q L) (towerW P L)) (profileVector P Q N))=
 62428          ((profileAffinity P Q N/profileAffinity P Q L:ℝ):ℂ) := by
 62429    unfold profileVector
 62430    rw [←towerPi_compat hLN (relativeFilter (towerW Q L) (towerW P L)),
 62431      ←mul_apply_eq_comp,←towerPi_mul]
 62432    change omegaState P (towerPi P _)=_
 62433    rw [omegaState_pi,profile_trace_push,relative_filter_reverse _ _ (towerW_pos Q L) (towerW_pos P L),
 62434      tState_one,one_mul]
 62435  
 62436  #print axioms site_affinity_positive
 62437  #print axioms site_affinity_le_one
 62438  #print axioms profile_affinity_positive
 62439  #print axioms profile_affinity_le_one
 62440  #print axioms profile_affinity_succ
 62441  #print axioms profile_affinity_product
 62442  #print axioms relative_trace
 62443  #print axioms profile_filter_step
 62444  #print axioms profile_trace_step
 62445  #print axioms profile_trace_push
 62446  #print axioms profile_filter_square_state
 62447  #print axioms profile_vectors_overlap
 62448  #print axioms profile_vectors_distance
 62449  #print axioms profile_inverse_overlap
 62450  end
 62451  end ChatgptAudit.Profile026
 62452  ''',
 62453      "TGLExt/RelativeProfilePreparation.lean":
 62454  r'''-- ---------------------------------------------------------------------
 62455  -- PEDRA DA BANCADA CHATGPT — ENTREGA_026 (06/09/2026), transposta em 06/09/2026
 62456  -- Lote 024..026: a perturbacao de GIBBS realizada no mesmo Hilbert da torre (estado fiel,
 62457  --   normalizado, distinto da orbita modular; resposta quadratica; calor/fonte por normalizacao);
 62458  --   o LIMITE TERMICO: para perfil constante nao tracial a preparacao NAO tem limite em norma
 62459  --   (nao-Cauchy) e o acoplamento da torre e ilimitado; corte com escala escolhida; AFINIDADE:
 62460  --   criterio exato (Cauchy <=> afinidade-limite > 0), estado global no Hilbert original, fiel e
 62461  --   ciclico; perfil gradual (muda em infinitos sitios, ainda fiel). Estatuto [REAL / INPUT / OPEN]:
 62462  --   selecao fisica, area, H3 dinamico, dimensao/assinatura, globalizacao e a classificacao geral
 62463  --   dos estados normais (disjuncao) seguem INPUT/OPEN — a bancada NAO promoveu nao-Cauchy a teorema
 62464  --   geral de disjuncao nem importou Kakutani.
 62465  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100%; manifestos 202/206/220;
 62466  --   3/3 auditores da bancada exit 0; recompilacao INDEPENDENTE 22/22, axiomas no trio; guarda de
 62467  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 62468  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 62469  -- ---------------------------------------------------------------------
 62470  import TGLExt.ThermalLimitControls
 62471  import TGLExt.SignatureInTheLimit
 62472  
 62473  set_option autoImplicit false
 62474  set_option maxHeartbeats 16000000
 62475  namespace ChatgptAudit.Profile026
 62476  open Matrix Filter Topology Set TGLExt ChatgptAudit.Thermal024 ChatgptAudit.Thermal025
 62477  open scoped ComplexOrder Kronecker
 62478  noncomputable section
 62479  
 62480  def relativeFilter {ι : Type} [DecidableEq ι] (p q : ι → ℝ) : Matrix ι ι ℂ :=
 62481    Matrix.diagonal (fun i => (Real.sqrt (q i/p i) : ℂ))
 62482  
 62483  def profileVector (P Q : SiteProfile) (N : ℕ) : TowerHilbert P :=
 62484    towerPi P (relativeFilter (towerW P N) (towerW Q N)) (hOmega P)
 62485  
 62486  def profileState (P Q : SiteProfile) (N : ℕ)
 62487      (A : TowerHilbert P →L[ℂ] TowerHilbert P) : ℂ :=
 62488    inner ℂ (profileVector P Q N) (A (profileVector P Q N))
 62489  
 62490  theorem relative_filter_self_adjoint {ι : Type} [DecidableEq ι] (p q : ι → ℝ) :
 62491      (relativeFilter p q)ᴴ=relativeFilter p q := by
 62492    ext i j
 62493    by_cases hij : i=j
 62494    · subst j; simp [relativeFilter]
 62495    · simp [relativeFilter,Matrix.conjTranspose_apply,Matrix.diagonal_apply_ne _ hij,
 62496        Matrix.diagonal_apply_ne _ (Ne.symm hij)]
 62497  
 62498  theorem relative_weighted_square (p q : ℝ) (hp : 0<p) (hq : 0≤q) :
 62499      p*(Real.sqrt (q/p))^2=q := by
 62500    rw [Real.sq_sqrt (div_nonneg hq hp.le)]
 62501    field_simp [ne_of_gt hp]
 62502  
 62503  theorem relative_amplitude_product (p q r z : ℝ) (hp : 0<p) (hq : 0≤q) :
 62504      Real.sqrt ((q*z)/(p*r))=Real.sqrt (q/p)*Real.sqrt (z/r) := by
 62505    rw [show (q*z)/(p*r)=(q/p)*(z/r) from (div_mul_div_comm q p z r).symm]
 62506    exact Real.sqrt_mul (div_nonneg hq hp.le) _
 62507  
 62508  theorem relative_filter_product {ι κ : Type} [DecidableEq ι] [DecidableEq κ]
 62509      (p q : ι → ℝ) (r z : κ → ℝ) (hp : ∀ i, 0<p i) (hq : ∀ i, 0≤q i) :
 62510      relativeFilter (productWeights p r) (productWeights q z)=
 62511        (relativeFilter p q) ⊗ₖ (relativeFilter r z) := by
 62512    rw [relativeFilter,relativeFilter,relativeFilter,Matrix.diagonal_kronecker_diagonal]
 62513    congr 1
 62514    funext x
 62515    simp only [productWeights,relative_amplitude_product _ _ _ _ (hp _) (hq _),Complex.ofReal_mul]
 62516  
 62517  theorem relative_filter_local_state {ι : Type} [Fintype ι] [DecidableEq ι]
 62518      (p q : ι → ℝ) (hp : ∀ i, 0<p i) (hq : ∀ i, 0≤q i) (a : Matrix ι ι ℂ) :
 62519      (∑ i, (p i:ℂ)*((relativeFilter p q)ᴴ*a*relativeFilter p q) i i)=
 62520        ∑ i, (q i:ℂ)*a i i := by
 62521    rw [relative_filter_self_adjoint]
 62522    apply Finset.sum_congr rfl
 62523    intro i _
 62524    have hc : (p i:ℂ)*(Real.sqrt (q i/p i):ℂ)^2=(q i:ℂ) := by
 62525      exact_mod_cast relative_weighted_square (p i) (q i) (hp i) (hq i)
 62526    simp only [relativeFilter,Matrix.diagonal_mul,Matrix.mul_diagonal]
 62527    calc
 62528      (p i:ℂ)*((Real.sqrt (q i/p i):ℂ)*a i i*(Real.sqrt (q i/p i):ℂ))=
 62529        ((p i:ℂ)*(Real.sqrt (q i/p i):ℂ)^2)*a i i := by ring
 62530      _=_ := by rw [hc]
 62531  
 62532  theorem profile_state_local (P Q : SiteProfile) (N : ℕ)
 62533      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 62534      profileState P Q N (towerPi P a)=tState Q N a := by
 62535    change inner ℂ (towerPi P _ (hOmega P)) (towerPi P a (towerPi P _ (hOmega P)))=_
 62536    rw [←mul_apply_eq_comp,←towerPi_mul,tower_local_vectors_inner P (le_refl N),
 62537      tPush_self,tInner]
 62538    simpa only [tState,mul_assoc] using
 62539      relative_filter_local_state (towerW P N) (towerW Q N) (towerW_pos P N)
 62540        (fun i => (towerW_pos Q N i).le) a
 62541  
 62542  theorem profile_state_one (P Q : SiteProfile) (N : ℕ) : profileState P Q N 1=1 := by
 62543    rw [←towerPi_one (P := P) N,profile_state_local,tState_one]
 62544  
 62545  theorem profile_vector_norm (P Q : SiteProfile) (N : ℕ) : ‖profileVector P Q N‖=1 := by
 62546    have hh := profile_state_one P Q N
 62547    change inner ℂ (profileVector P Q N) (profileVector P Q N)=1 at hh
 62548    have hn : ‖profileVector P Q N‖^2=1 := by
 62549      rw [norm_sq_eq_re_inner (𝕜 := ℂ),hh]; rfl
 62550    nlinarith [norm_nonneg (profileVector P Q N)]
 62551  
 62552  theorem profile_state_marginal (P Q : SiteProfile) {L N : ℕ} (hLN : L≤N)
 62553      (a : Matrix (chainIdx L) (chainIdx L) ℂ) :
````
