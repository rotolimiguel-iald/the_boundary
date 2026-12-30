<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 13 de 542 · reading edition, part 13 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 13.686 a 15.054 do um.py; bytes [947086, 1017495) da fonte (o original exato desta faixa: `curl -L -r 947086-1017494 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0012.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0014.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0013.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 13686    rw [transition_positive_product, transition_star]
 13687    have hb := unitary_optical_balance S hS
 13688    change displacement S + star (displacement S) +
 13689      star (displacement S) * displacement S = 0 at hb
 13690    calc
 13691      (-Complex.I) • (transition S - Complex.I • star (displacement S)) =
 13692          -(displacement S + star (displacement S)) := by
 13693        simp only [transition, smul_sub, smul_smul]
 13694        norm_num
 13695        abel
 13696      _ = star (displacement S) * displacement S -
 13697          (displacement S + star (displacement S) +
 13698            star (displacement S) * displacement S) := by abel
 13699      _ = star (displacement S) * displacement S := by rw [hb]; simp
 13700  
 13701  theorem transition_product {R : Type*} [Ring R] [Algebra ℂ R] (S V : R) :
 13702      transition (S * V) =
 13703        transition S + transition V + Complex.I • (transition S * transition V) := by
 13704    simp only [transition, displacement_product, smul_add,
 13705      smul_mul_assoc, mul_smul_comm, smul_smul]
 13706    norm_num
 13707  
 13708  /-- The forward matrix element equals total transition probability in that channel. -/
 13709  theorem matrix_optical_channel {n : Type*} [Fintype n] [DecidableEq n]
 13710      (S : Matrix n n ℂ) (hS : S ∈ unitary (Matrix n n ℂ)) (j : n) :
 13711      2 * (transition S j j).im = ∑ k, Complex.normSq (transition S k j) := by
 13712    have hh := congrArg (fun M : Matrix n n ℂ => (M j j).re) (exact_optical_identity S hS)
 13713    simp only [Matrix.smul_apply, smul_eq_mul, Matrix.sub_apply, Matrix.star_eq_conjTranspose,
 13714      Matrix.conjTranspose_apply, Matrix.mul_apply] at hh
 13715    simpa [Complex.mul_re, Complex.normSq_apply, pow_two, two_mul] using hh
 13716  
 13717  /-- Direct instance on the canonical boundary S matrix. -/
 13718  theorem boundary_exact_optical (theta : ℝ) :
 13719      (-Complex.I) • (transition (Smat theta) - star (transition (Smat theta))) =
 13720        star (transition (Smat theta)) * transition (Smat theta) :=
 13721    exact_optical_identity (Smat theta) (Smat_mem_unitary theta)
 13722  
 13723  /-- The existing tower orbit may have noncommuting self-adjoint generators. -/
 13724  theorem tower_orbit_exact_optical (P : SiteProfile)
 13725      (A C : TowerHilbert P →L[ℂ] TowerHilbert P)
 13726      (hA : IsSelfAdjoint A) (hC : IsSelfAdjoint C) (s t : ℝ) :
 13727      (-Complex.I) •
 13728        (transition (operatorOrbit P A C s t) - star (transition (operatorOrbit P A C s t))) =
 13729        star (transition (operatorOrbit P A C s t)) * transition (operatorOrbit P A C s t) :=
 13730    exact_optical_identity _ (orbit_unitary P A C hA hC s t)
 13731  
 13732  /-- A concrete instance within the existing tower, using its Pauli observables. -/
 13733  theorem pauli_orbit_exact_optical (P : SiteProfile) (n : ℕ) (s t : ℝ) :
 13734      let S := operatorOrbit P (sitePauliX P n) (sitePauliY P n) s t
 13735      (-Complex.I) • (transition S - star (transition S)) =
 13736        star (transition S) * transition S :=
 13737    tower_orbit_exact_optical P _ _ (site_pauli_x_selfadjoint P n)
 13738      (site_pauli_y_selfadjoint P n) s t
 13739  
 13740  /-- Direct nonlinear composition law on the existing noncommuting orbit. -/
 13741  theorem tower_orbit_transition_product (P : SiteProfile)
 13742      (A C : TowerHilbert P →L[ℂ] TowerHilbert P) (s t : ℝ) :
 13743      transition (operatorOrbit P A C s t) =
 13744        transition (ChatgptAudit.Angular034.boundedPhase P A s) +
 13745        transition (ChatgptAudit.Angular034.boundedPhase P C t) +
 13746        Complex.I • (transition (ChatgptAudit.Angular034.boundedPhase P A s) *
 13747          transition (ChatgptAudit.Angular034.boundedPhase P C t)) :=
 13748    transition_product _ _
 13749  
 13750  /-- The canonical first Taylor polynomial, used as a negative control. -/
 13751  def linearBoundary (theta : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
 13752    1 + (theta : ℂ) • Grot
 13753  
 13754  theorem linear_boundary_defect (theta : ℝ) :
 13755      (linearBoundary theta)ᴴ * linearBoundary theta =
 13756        (1 + (theta : ℂ)^2) • (1 : Matrix (Fin 2) (Fin 2) ℂ) := by
 13757    ext i j
 13758    fin_cases i <;> fin_cases j <;>
 13759      simp [linearBoundary, Grot, Matrix.mul_apply, Fin.sum_univ_two,
 13760        Matrix.conjTranspose_apply] <;> ring
 13761  
 13762  theorem nonzero_linear_boundary_not_unitary (theta : ℝ) (ht : theta ≠ 0) :
 13763      linearBoundary theta ∉ unitary (Matrix (Fin 2) (Fin 2) ℂ) := by
 13764    intro h
 13765    have he := (Unitary.mem_iff.mp h).1
 13766    change (linearBoundary theta)ᴴ * linearBoundary theta = 1 at he
 13767    rw [linear_boundary_defect] at he
 13768    have hz := congrArg (fun M : Matrix (Fin 2) (Fin 2) ℂ => M 0 0) he
 13769    simp only [Matrix.smul_apply, Matrix.one_apply_eq, smul_eq_mul, mul_one] at hz
 13770    have hs : (theta : ℂ)^2 = 0 := by linear_combination hz
 13771    have hr : theta^2 = 0 := by exact_mod_cast hs
 13772    apply ht
 13773    nlinarith
 13774  
 13775  end
 13776  
 13777  #print axioms displacement
 13778  #print axioms opticalBalance
 13779  #print axioms optical_balance_eq
 13780  #print axioms optical_balance_zero_iff
 13781  #print axioms unitary_optical_balance
 13782  #print axioms displacement_product
 13783  #print axioms displacement_order_difference
 13784  #print axioms transition
 13785  #print axioms transition_reconstructs
 13786  #print axioms transition_star
 13787  #print axioms transition_positive_product
 13788  #print axioms exact_optical_identity
 13789  #print axioms transition_product
 13790  #print axioms matrix_optical_channel
 13791  #print axioms boundary_exact_optical
 13792  #print axioms tower_orbit_exact_optical
 13793  #print axioms pauli_orbit_exact_optical
 13794  #print axioms tower_orbit_transition_product
 13795  #print axioms linearBoundary
 13796  #print axioms linear_boundary_defect
 13797  #print axioms nonzero_linear_boundary_not_unitary
 13798  end ChatgptAudit.OpticalS
 13799  ''',
 13800      "TGLExt/ConeVolumeReconstruction.lean":
 13801  r'''-- ---------------------------------------------------------------------
 13802  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 13803  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 13804  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 13805  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 13806  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 13807  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 13808  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 13809  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 13810  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 13811  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 13812  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 13813  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 13814  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 13815  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 13816  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 13817  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 13818  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 13819  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 13820  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 13821  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 13822  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 13823  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 13824  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 13825  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 13826  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 13827  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 13828  -- ---------------------------------------------------------------------
 13829  import TGLExt.TensorNullCone
 13830  
 13831  set_option autoImplicit false
 13832  set_option maxHeartbeats 2400000
 13833  
 13834  namespace ChatgptAudit.ConeVolume
 13835  open Matrix TGLExt ChatgptAudit
 13836  noncomputable section
 13837  
 13838  /-- Coordinate volume density; its change of chart is not asserted here. -/
 13839  def metricVolumeDensity (g : Tensor4) : ℝ := Real.sqrt |g.det|
 13840  
 13841  theorem tensor_quad_smul (c : ℝ) (g : Tensor4) (v : SpacetimeVector) :
 13842      tensorQuad (c • g) v = c * tensorQuad g v := by
 13843    simp [tensorQuad, Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul]
 13844  
 13845  theorem positive_fourth_power_one (c : ℝ) (hc : 0 < c) (hp : c^4 = 1) : c = 1 := by
 13846    have hfactor : (c^2-1)*(c^2+1) = 0 := by nlinarith only [hp]
 13847    have hplus : c^2+1 ≠ 0 := by positivity
 13848    have hsq : c^2 = 1 := sub_eq_zero.mp ((mul_eq_zero.mp hfactor).resolve_right hplus)
 13849    have hfactor2 : (c-1)*(c+1) = 0 := by nlinarith only [hsq]
 13850    have hplus2 : c+1 ≠ 0 := by positivity
 13851    exact sub_eq_zero.mp ((mul_eq_zero.mp hfactor2).resolve_right hplus2)
 13852  
 13853  /-- Null directions first force conformality; a common positive direction fixes its sign. -/
 13854  theorem common_positive_null_cone_proportional
 13855      (A g : Tensor4) (hA : Aᵀ = A) (hg : LorentzByCongruence g)
 13856      (hcone : ∀ v, tensorQuad g v = 0 → tensorQuad A v = 0)
 13857      (u : SpacetimeVector) (hgu : 0 < tensorQuad g u) (hAu : 0 < tensorQuad A u) :
 13858      ∃ c : ℝ, 0 < c ∧ A = c • g := by
 13859    obtain ⟨c,hc⟩ := lorentz_tensor_null_rigidity A g hA hg hcone
 13860    refine ⟨c,?_,hc⟩
 13861    rw [hc,tensor_quad_smul] at hAu
 13862    exact (mul_pos_iff_of_pos_right hgu).mp hAu
 13863  
 13864  /-- Equality of the signed determinant is a useful intermediate normalization. -/
 13865  theorem same_null_cone_determinant_and_sign
 13866      (A g : Tensor4) (hA : Aᵀ = A) (hg : LorentzByCongruence g)
 13867      (hcone : ∀ v, tensorQuad g v = 0 → tensorQuad A v = 0)
 13868      (hdet : A.det = g.det) (hne : g.det ≠ 0)
 13869      (u : SpacetimeVector) (hgu : 0 < tensorQuad g u) (hAu : 0 < tensorQuad A u) :
 13870      A = g := by
 13871    obtain ⟨c,hc,hAg⟩ := common_positive_null_cone_proportional A g hA hg hcone u hgu hAu
 13872    rw [hAg,Matrix.det_smul] at hdet
 13873    simp only [Fintype.card_fin] at hdet
 13874    have hp : c^4 = 1 := mul_right_cancel₀ hne (hdet.trans (one_mul g.det).symm)
 13875    rw [hAg,positive_fourth_power_one c hc hp,one_smul]
 13876  
 13877  /-- Equal nonnegative volume densities determine equal absolute determinants. -/
 13878  theorem equal_volume_density_absolute_determinant (A g : Tensor4)
 13879      (hv : metricVolumeDensity A = metricVolumeDensity g) : |A.det| = |g.det| := by
 13880    have h := congrArg (fun r : ℝ => r^2) hv
 13881    simpa only [metricVolumeDensity,Real.sq_sqrt (abs_nonneg _)] using h
 13882  
 13883  /-- Pointwise uniqueness for arbitrary Lorentzian metrics, without a metric ansatz.
 13884  The causal origin of the cone and the origin of the volume reading remain inputs. -/
 13885  theorem same_null_cone_volume_and_sign
 13886      (A g : Tensor4) (hA : Aᵀ = A) (hg : LorentzByCongruence g)
 13887      (hcone : ∀ v, tensorQuad g v = 0 → tensorQuad A v = 0)
 13888      (hvolume : metricVolumeDensity A = metricVolumeDensity g) (hne : g.det ≠ 0)
 13889      (u : SpacetimeVector) (hgu : 0 < tensorQuad g u) (hAu : 0 < tensorQuad A u) :
 13890      A = g := by
 13891    obtain ⟨c,hc,hAg⟩ := common_positive_null_cone_proportional A g hA hg hcone u hgu hAu
 13892    have habs := equal_volume_density_absolute_determinant A g hvolume
 13893    rw [hAg,Matrix.det_smul] at habs
 13894    simp only [Fintype.card_fin,abs_mul,abs_of_nonneg (by positivity : 0 ≤ c^4)] at habs
 13895    have hp : c^4 = 1 := mul_right_cancel₀ (abs_ne_zero.mpr hne)
 13896      (habs.trans (one_mul |g.det|).symm)
 13897    rw [hAg,positive_fourth_power_one c hc hp,one_smul]
 13898  
 13899  /-- A mathematical record schema, not a construction of physical observables. -/
 13900  structure ConeVolumeRecord where
 13901    nullDirections : Set SpacetimeVector
 13902    density : ℝ
 13903    positiveDirection : SpacetimeVector
 13904  
 13905  /-- A candidate metric realizes the recorded cone, volume and sign convention. -/
 13906  def RealizesConeVolume (R : ConeVolumeRecord) (g : Tensor4) : Prop :=
 13907    gᵀ = g ∧ LorentzByCongruence g ∧ g.det ≠ 0 ∧
 13908    (∀ v, v ∈ R.nullDirections ↔ tensorQuad g v = 0) ∧
 13909    metricVolumeDensity g = R.density ∧ 0 < tensorQuad g R.positiveDirection
 13910  
 13911  /-- At most one metric realizes a record; existence is a separate obligation. -/
 13912  theorem cone_volume_record_unique (R : ConeVolumeRecord) (A g : Tensor4)
 13913      (hA : RealizesConeVolume R A) (hg : RealizesConeVolume R g) : A = g := by
 13914    rcases hA with ⟨hAs,_,_,hAn,hAv,hAu⟩
 13915    rcases hg with ⟨_,hgL,hgn,hgc,hgv,hgu⟩
 13916    exact same_null_cone_volume_and_sign A g hAs hgL
 13917      (fun v hv => (hAn v).mp ((hgc v).mpr hv)) (hAv.trans hgv.symm)
 13918      hgn R.positiveDirection hgu hAu
 13919  
 13920  /-- Field uniqueness is pointwise on any coordinate domain; no constant factor is assumed. -/
 13921  theorem cone_volume_field_unique {X : Type} (R : X → ConeVolumeRecord)
 13922      (A g : X → Tensor4)
 13923      (hA : ∀ x, RealizesConeVolume (R x) (A x))
 13924      (hg : ∀ x, RealizesConeVolume (R x) (g x)) : A = g := by
 13925    funext x
 13926    exact cone_volume_record_unique (R x) (A x) (g x) (hA x) (hg x)
 13927  
 13928  /-- Rescaling preserves all null directions if its factor is nonzero. -/
 13929  theorem nonzero_rescaling_preserves_null_cone (g : Tensor4) (c : ℝ) (hc : c ≠ 0)
 13930      (v : SpacetimeVector) : tensorQuad (c • g) v = 0 ↔ tensorQuad g v = 0 := by
 13931    rw [tensor_quad_smul,mul_eq_zero]
 13932    simp only [hc,false_or]
 13933  
 13934  /-- Without volume normalization, a positive rescaling preserves the cone and sign. -/
 13935  theorem volume_omission_control :
 13936      (∀ v, tensorQuad ((2:ℝ) • eta4) v = 0 ↔ tensorQuad eta4 v = 0) ∧
 13937      0 < tensorQuad eta4 (![1,0,0,0] : SpacetimeVector) ∧
 13938      0 < tensorQuad ((2:ℝ) • eta4) (![1,0,0,0] : SpacetimeVector) ∧
 13939      (2:ℝ) • eta4 ≠ eta4 := by
 13940    refine ⟨fun v => nonzero_rescaling_preserves_null_cone eta4 2 (by norm_num) v,?_,?_,?_⟩
 13941    · norm_num [tensorQuad_eta]
 13942    · rw [tensor_quad_smul,tensorQuad_eta]
 13943      norm_num
 13944    · intro h
 13945      have he := congrArg (fun A : Tensor4 => tensorQuad A ![1,0,0,0]) h
 13946      rw [tensor_quad_smul,tensorQuad_eta] at he
 13947      norm_num at he
 13948  
 13949  /-- Reversing the metric sign preserves the volume in dimension four. -/
 13950  theorem sign_reversal_volume (g : Tensor4) :
 13951      metricVolumeDensity ((-1:ℝ) • g) = metricVolumeDensity g := by
 13952    unfold metricVolumeDensity
 13953    rw [Matrix.det_smul]
 13954    norm_num
 13955  
 13956  /-- Without a sign convention, cone and volume cannot distinguish g from -g. -/
 13957  theorem sign_omission_control :
 13958      (∀ v, tensorQuad ((-1:ℝ) • eta4) v = 0 ↔ tensorQuad eta4 v = 0) ∧
 13959      metricVolumeDensity ((-1:ℝ) • eta4) = metricVolumeDensity eta4 ∧
 13960      (-1:ℝ) • eta4 ≠ eta4 := by
 13961    refine ⟨fun v => nonzero_rescaling_preserves_null_cone eta4 (-1) (by norm_num) v,
 13962      sign_reversal_volume eta4,?_⟩
 13963    intro h
 13964    have he := congrArg (fun A : Tensor4 => tensorQuad A ![1,0,0,0]) h
 13965    rw [tensor_quad_smul,tensorQuad_eta] at he
 13966    norm_num at he
 13967  
 13968  #print axioms metricVolumeDensity
 13969  #print axioms tensor_quad_smul
 13970  #print axioms positive_fourth_power_one
 13971  #print axioms common_positive_null_cone_proportional
 13972  #print axioms same_null_cone_determinant_and_sign
 13973  #print axioms equal_volume_density_absolute_determinant
 13974  #print axioms same_null_cone_volume_and_sign
 13975  #print axioms ConeVolumeRecord
 13976  #print axioms RealizesConeVolume
 13977  #print axioms cone_volume_record_unique
 13978  #print axioms cone_volume_field_unique
 13979  #print axioms nonzero_rescaling_preserves_null_cone
 13980  #print axioms volume_omission_control
 13981  #print axioms sign_reversal_volume
 13982  #print axioms sign_omission_control
 13983  
 13984  end
 13985  end ChatgptAudit.ConeVolume
 13986  ''',
 13987      "TGLExt/GeneralMetricEinstein.lean":
 13988  r'''-- ---------------------------------------------------------------------
 13989  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 13990  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 13991  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 13992  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 13993  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 13994  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 13995  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 13996  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 13997  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 13998  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 13999  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 14000  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 14001  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 14002  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 14003  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 14004  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 14005  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 14006  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 14007  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 14008  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 14009  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 14010  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 14011  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 14012  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 14013  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 14014  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 14015  -- ---------------------------------------------------------------------
 14016  import TGLExt.GeometricEinsteinReconstruction
 14017  
 14018  set_option autoImplicit false
 14019  set_option maxHeartbeats 2400000
 14020  
 14021  namespace ChatgptAudit.GeneralMetric
 14022  open Matrix Filter Topology TGLExt
 14023  open scoped ContDiff
 14024  noncomputable section
 14025  
 14026  def metricTraceScalar (gInv A : TensorField4) (x : Coordinate4) : ℝ :=
 14027    Matrix.trace (gInv x * A x) / 4
 14028  
 14029  theorem metric_inverse_unique (g leftInv rightInv : Tensor4)
 14030      (hl : leftInv * g = 1) (hr : g * rightInv = 1) :
 14031      leftInv = rightInv := by
 14032    calc
 14033      leftInv = leftInv * (g * rightInv) := by rw [hr, mul_one]
 14034      _ = (leftInv * g) * rightInv := (mul_assoc _ _ _).symm
 14035      _ = rightInv := by rw [hl, one_mul]
 14036  
 14037  theorem trace_recovers_metric_multiple (g gInv : Tensor4) (c : ℝ)
 14038      (hl : gInv * g = 1) : Matrix.trace (gInv * (c • g)) / 4 = c := by
 14039    rw [Matrix.mul_smul, hl, Matrix.trace_smul]
 14040    norm_num
 14041  
 14042  theorem null_tensor_eq_metric_trace (g gInv A : Tensor4)
 14043      (hl : gInv * g = 1) (hg : LorentzByCongruence g) (hs : Aᵀ = A)
 14044      (hn : ∀ v, tensorQuad g v = 0 → tensorQuad A v = 0) :
 14045      A = (Matrix.trace (gInv * A) / 4) • g := by
 14046    obtain ⟨c, hc⟩ := lorentz_tensor_null_rigidity A g hs hg hn
 14047    rw [hc, trace_recovers_metric_multiple g gInv c hl]
 14048  
 14049  theorem metric_trace_scalar_differentiable
 14050      (U : Set Coordinate4) (gInv A : TensorField4)
 14051      (hgi : ∀ i j, DifferentiableOn ℝ (fun x => gInv x i j) U)
 14052      (hA : ∀ i j, DifferentiableOn ℝ (fun x => A x i j) U) :
 14053      DifferentiableOn ℝ (metricTraceScalar gInv A) U := by
 14054    unfold metricTraceScalar Matrix.trace
 14055    simp only [Matrix.diag, Matrix.mul_apply]
 14056    fun_prop
 14057  
 14058  theorem metric_conserved_null_tensor
 14059      (U : Set Coordinate4) (hU : IsOpen U) (hconn : IsPreconnected U)
 14060      (g gInv A : TensorField4)
 14061      (hgs : ∀ x∈U, (g x)ᵀ = g x)
 14062      (hl : ∀ x∈U, gInv x * g x = 1) (hr : ∀ x∈U, g x * gInv x = 1)
 14063      (hLor : ∀ x∈U, LorentzByCongruence (g x))
 14064      (hg : ∀ i j, DifferentiableOn ℝ (fun x => g x i j) U)
 14065      (hgi : ∀ i j, DifferentiableOn ℝ (fun x => gInv x i j) U)
 14066      (hA : ∀ i j, DifferentiableOn ℝ (fun x => A x i j) U)
 14067      (hs : ∀ x∈U, (A x)ᵀ = A x)
 14068      (hn : ∀ x∈U, ∀ v, tensorQuad (g x) v = 0 → tensorQuad (A x) v = 0)
 14069      (hd : ∀ x∈U, ∀ j,
 14070        tensorFieldDivergence gInv (leviCivitaField g gInv) A x j = 0) :
 14071      ∃ c : ℝ, ∀ x∈U, A x = c • g x := by
 14072    have heq : Set.EqOn A (fun x => metricTraceScalar gInv A x • g x) U := by
 14073      intro x hx
 14074      exact null_tensor_eq_metric_trace (g x) (gInv x) (A x)
 14075        (hl x hx) (hLor x hx) (hs x hx) (hn x hx)
 14076    have hdiv : ∀ x∈U, ∀ j, tensorFieldDivergence gInv (leviCivitaField g gInv)
 14077        (fun x => metricTraceScalar gInv A x • g x) x j = 0 := by
 14078      intro x hx j
 14079      rw [← tensorFieldDivergence_congr_on U hU gInv (leviCivitaField g gInv)
 14080        A (fun x => metricTraceScalar gInv A x • g x) heq x hx]
 14081      exact hd x hx j
 14082    obtain ⟨c, hc⟩ := levi_civita_conserved_scalar_is_constant U hU hconn g gInv
 14083      hgs hl hr (metricTraceScalar gInv A)
 14084      (metric_trace_scalar_differentiable U gInv A hgi hA) hg hdiv
 14085    refine ⟨c, ?_⟩
 14086    intro x hx
 14087    exact (heq hx).trans (congrArg (fun z : ℝ => z • g x) (hc x hx))
 14088  
 14089  theorem metric_conserved_null_balance
 14090      (U : Set Coordinate4) (hU : IsOpen U) (hconn : IsPreconnected U)
 14091      (g gInv G T : TensorField4) (coupling : ℝ)
 14092      (hgs : ∀ x∈U, (g x)ᵀ = g x)
 14093      (hl : ∀ x∈U, gInv x * g x = 1) (hr : ∀ x∈U, g x * gInv x = 1)
 14094      (hLor : ∀ x∈U, LorentzByCongruence (g x))
 14095      (hg : ∀ i j, DifferentiableOn ℝ (fun x => g x i j) U)
 14096      (hgi : ∀ i j, DifferentiableOn ℝ (fun x => gInv x i j) U)
 14097      (hG : ∀ i j, DifferentiableOn ℝ (fun x => G x i j) U)
 14098      (hT : ∀ i j, DifferentiableOn ℝ (fun x => T x i j) U)
 14099      (hsG : ∀ x∈U, (G x)ᵀ = G x) (hsT : ∀ x∈U, (T x)ᵀ = T x)
 14100      (hn : ∀ x∈U, ∀ v, tensorQuad (g x) v = 0 →
 14101        tensorQuad (G x - coupling • T x) v = 0)
 14102      (hdG : ∀ x∈U, ∀ j,
 14103        tensorFieldDivergence gInv (leviCivitaField g gInv) G x j = 0)
 14104      (hdT : ∀ x∈U, ∀ j,
 14105        tensorFieldDivergence gInv (leviCivitaField g gInv) T x j = 0) :
 14106      ∃ cosmological : ℝ, ∀ x∈U, G x + cosmological • g x = coupling • T x := by
 14107    have hA : ∀ i j, DifferentiableOn ℝ (fun x => (G x - coupling • T x) i j) U := by
 14108      intro i j
 14109      exact (hG i j).sub ((hT i j).const_mul coupling)
 14110    have hs : ∀ x∈U, (G x - coupling • T x)ᵀ = G x - coupling • T x := by
 14111      intro x hx
 14112      simp only [Matrix.transpose_sub, Matrix.transpose_smul, hsG x hx, hsT x hx]
 14113    have hd : ∀ x∈U, ∀ j, tensorFieldDivergence gInv (leviCivitaField g gInv)
 14114        (fun x => G x - coupling • T x) x j = 0 := by
 14115      intro x hx j
 14116      have hgAt : ∀ i k, DifferentiableAt ℝ (fun y => G y i k) x :=
 14117        fun i k => (hG i k).differentiableAt (hU.mem_nhds hx)
 14118      have htAt : ∀ i k, DifferentiableAt ℝ (fun y => T y i k) x :=
 14119        fun i k => (hT i k).differentiableAt (hU.mem_nhds hx)
 14120      rw [tensorFieldDivergence_sub _ _ G (fun y => coupling • T y) x hgAt
 14121        (fun i k => (htAt i k).const_mul coupling) j,
 14122        tensorFieldDivergence_const_smul _ _ coupling T x htAt j,
 14123        hdG x hx j, hdT x hx j, mul_zero, sub_zero]
 14124    obtain ⟨c, hc⟩ := metric_conserved_null_tensor U hU hconn g gInv
 14125      (fun x => G x - coupling • T x) hgs hl hr hLor hg hgi hA hs hn hd
 14126    refine ⟨-c, ?_⟩
 14127    intro x hx
 14128    rw [neg_smul, ← hc x hx]
 14129    abel
 14130  
 14131  theorem metric_einstein_equation_from_ricci_null_balance
 14132      (U : Set Coordinate4) (hU : IsOpen U) (hconn : IsPreconnected U)
 14133      (g gInv T : TensorField4) (coupling : ℝ)
 14134      (hgs : ∀ x∈U, (g x)ᵀ = g x)
 14135      (hl : ∀ x∈U, gInv x * g x = 1) (hr : ∀ x∈U, g x * gInv x = 1)
 14136      (hLor : ∀ x∈U, LorentzByCongruence (g x))
 14137      (hg : SmoothMatrixOn U g) (hgi : SmoothMatrixOn U gInv)
 14138      (hT : ∀ i j, DifferentiableOn ℝ (fun x => T x i j) U)
 14139      (hsT : ∀ x∈U, (T x)ᵀ = T x)
 14140      (hn : ∀ x∈U, ∀ v, tensorQuad (g x) v = 0 →
 14141        tensorQuad (coordinateRicci (leviCivitaField g gInv) x - coupling • T x) v = 0)
 14142      (hdT : ∀ x∈U, ∀ j,
 14143        tensorFieldDivergence gInv (leviCivitaField g gInv) T x j = 0) :
 14144      ∃ cosmological : ℝ, ∀ x∈U,
 14145        geometricEinsteinTensor g gInv (leviCivitaField g gInv) x +
 14146        cosmological • g x = coupling • T x := by
 14147    let Gamma := leviCivitaField g gInv
 14148    let G := geometricEinsteinTensor g gInv Gamma
 14149    have hGamma : SmoothConnectionOn U Gamma :=
 14150      levi_civita_field_smooth U hU g gInv hg hgi
 14151    have hm : MetricCompatibleOn U g Gamma :=
 14152      levi_civita_field_metric_compatible U hU g gInv hgs hl hr
 14153    have ht : ∀ x∈U, ∀ i j l, Gamma x i l j = Gamma x j l i :=
 14154      levi_civita_field_torsion_free U hU g gInv hgs
 14155    have hG : ∀ i j, DifferentiableOn ℝ (fun x => G x i j) U :=
 14156      fun i j => (geometric_einstein_smooth U hU g gInv Gamma hg hgi hGamma i j).differentiableOn (by simp)
 14157    have hsG : ∀ x∈U, (G x)ᵀ = G x :=
 14158      fun x hx => geometric_einstein_symmetric U hU g gInv Gamma hg hGamma hm ht
 14159        x hx (hgs x hx) (hl x hx)
 14160    have hdG : ∀ x∈U, ∀ j, tensorFieldDivergence gInv Gamma G x j = 0 :=
 14161      fun x hx j => geometric_einstein_conserved U hU g gInv Gamma hg hgi hGamma
 14162        hm hgs ht hl hr x hx j
 14163    have hnG : ∀ x∈U, ∀ v, tensorQuad (g x) v = 0 →
 14164        tensorQuad (G x - coupling • T x) v = 0 := by
 14165      intro x hx v hv
 14166      have he : G x - coupling • T x =
 14167          (coordinateRicci Gamma x - coupling • T x) -
 14168          (coordinateScalarCurvature gInv Gamma x / 2) • g x := by
 14169        change (coordinateRicci Gamma x -
 14170          (coordinateScalarCurvature gInv Gamma x / 2) • g x) - coupling • T x = _
 14171        abel
 14172      rw [he, tensorQuad_sub_smul, hv, mul_zero, sub_zero]
 14173      exact hn x hx v hv
 14174    exact metric_conserved_null_balance U hU hconn g gInv G T coupling hgs hl hr hLor
 14175      (fun i j => (hg i j).differentiableOn (by simp))
 14176      (fun i j => (hgi i j).differentiableOn (by simp)) hG hT hsG hsT hnG hdG hdT
 14177  
 14178  def metricInverse (g : TensorField4) : TensorField4 := fun x => (g x)⁻¹
 14179  
 14180  theorem lorentz_metric_symmetric (g : Tensor4) (hg : LorentzByCongruence g) :
 14181      gᵀ = g := by
 14182    obtain ⟨e, _, rfl⟩ := hg
 14183    exact congruence_symmetric e eta4 eta4_symm
 14184  
 14185  theorem lorentz_metric_det_negative (g : Tensor4) (hg : LorentzByCongruence g) :
 14186      g.det < 0 := by
 14187    obtain ⟨e, he, rfl⟩ := hg
 14188    change (solderMetric4 e).det < 0
 14189    exact solder4_lorentzian (isUnit_iff_ne_zero.mp he)
 14190  
 14191  theorem smooth_metric_determinant (U : Set Coordinate4) (g : TensorField4)
 14192      (hg : SmoothMatrixOn U g) :
 14193      ContDiffOn ℝ ∞ (fun x => (g x).det) U := by
 14194    simp_rw [Matrix.det_apply']
 14195    unfold SmoothMatrixOn at hg
 14196    fun_prop
 14197  
 14198  theorem smooth_metric_adjugate (U : Set Coordinate4) (g : TensorField4)
 14199      (hg : SmoothMatrixOn U g) :
 14200      SmoothMatrixOn U (fun x => (g x).adjugate) := by
 14201    intro i j
 14202    simp_rw [Matrix.adjugate_apply]
 14203    apply smooth_metric_determinant U (fun x => (g x).updateRow j (Pi.single i 1))
 14204    intro a b
 14205    by_cases h : a = j
 14206    · simp only [Matrix.updateRow_apply, h, if_true]
 14207      exact contDiffOn_const
 14208    · simp only [Matrix.updateRow_apply, h, if_false]
 14209      exact hg a b
 14210  
 14211  theorem constructed_metric_inverse_smooth
 14212      (U : Set Coordinate4) (g : TensorField4)
 14213      (hg : SmoothMatrixOn U g) (hLor : ∀ x∈U, LorentzByCongruence (g x)) :
 14214      SmoothMatrixOn U (metricInverse g) := by
 14215    have hd := (smooth_metric_determinant U g hg).inv
 14216      (fun x hx => ne_of_lt (lorentz_metric_det_negative (g x) (hLor x hx)))
 14217    have ha := smooth_metric_adjugate U g hg
 14218    intro i j
 14219    simpa only [metricInverse, Matrix.inv_def, Ring.inverse_eq_inv',
 14220      Matrix.smul_apply, smul_eq_mul] using hd.mul (ha i j)
 14221  
 14222  theorem constructed_metric_inverse_left (g : TensorField4) (x : Coordinate4)
 14223      (hg : LorentzByCongruence (g x)) : metricInverse g x * g x = 1 :=
 14224    Matrix.nonsing_inv_mul (g x)
 14225      (isUnit_iff_ne_zero.mpr (ne_of_lt (lorentz_metric_det_negative (g x) hg)))
 14226  
 14227  theorem constructed_metric_inverse_right (g : TensorField4) (x : Coordinate4)
 14228      (hg : LorentzByCongruence (g x)) : g x * metricInverse g x = 1 :=
 14229    Matrix.mul_nonsing_inv (g x)
 14230      (isUnit_iff_ne_zero.mpr (ne_of_lt (lorentz_metric_det_negative (g x) hg)))
 14231  
 14232  theorem metric_only_einstein_equation
 14233      (U : Set Coordinate4) (hU : IsOpen U) (hconn : IsPreconnected U)
 14234      (g T : TensorField4) (coupling : ℝ)
 14235      (hLor : ∀ x∈U, LorentzByCongruence (g x)) (hg : SmoothMatrixOn U g)
 14236      (hT : ∀ i j, DifferentiableOn ℝ (fun x => T x i j) U)
 14237      (hsT : ∀ x∈U, (T x)ᵀ = T x)
 14238      (hn : ∀ x∈U, ∀ v, tensorQuad (g x) v = 0 →
 14239        tensorQuad (coordinateRicci (leviCivitaField g (metricInverse g)) x -
 14240          coupling • T x) v = 0)
 14241      (hdT : ∀ x∈U, ∀ j,
 14242        tensorFieldDivergence (metricInverse g)
 14243          (leviCivitaField g (metricInverse g)) T x j = 0) :
 14244      ∃ cosmological : ℝ, ∀ x∈U,
 14245        geometricEinsteinTensor g (metricInverse g) (leviCivitaField g (metricInverse g)) x +
 14246        cosmological • g x = coupling • T x :=
 14247    metric_einstein_equation_from_ricci_null_balance U hU hconn g (metricInverse g) T coupling
 14248      (fun x hx => lorentz_metric_symmetric (g x) (hLor x hx))
 14249      (fun x hx => constructed_metric_inverse_left g x (hLor x hx))
 14250      (fun x hx => constructed_metric_inverse_right g x (hLor x hx))
 14251      hLor hg (constructed_metric_inverse_smooth U g hg hLor) hT hsT hn hdT
 14252  
 14253  #print axioms metricInverse
 14254  #print axioms lorentz_metric_symmetric
 14255  #print axioms lorentz_metric_det_negative
 14256  #print axioms smooth_metric_determinant
 14257  #print axioms smooth_metric_adjugate
 14258  #print axioms constructed_metric_inverse_smooth
 14259  #print axioms constructed_metric_inverse_left
 14260  #print axioms constructed_metric_inverse_right
 14261  #print axioms metric_only_einstein_equation
 14262  
 14263  #print axioms metricTraceScalar
 14264  #print axioms metric_inverse_unique
 14265  #print axioms trace_recovers_metric_multiple
 14266  #print axioms null_tensor_eq_metric_trace
 14267  #print axioms metric_trace_scalar_differentiable
 14268  #print axioms metric_conserved_null_tensor
 14269  #print axioms metric_conserved_null_balance
 14270  #print axioms metric_einstein_equation_from_ricci_null_balance
 14271  
 14272  end
 14273  end ChatgptAudit.GeneralMetric
 14274  ''',
 14275      "TGLExt/GeneralAngularTensorCodec.lean":
 14276  r'''-- ---------------------------------------------------------------------
 14277  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 14278  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 14279  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 14280  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 14281  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 14282  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 14283  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 14284  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 14285  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 14286  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 14287  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 14288  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 14289  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 14290  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 14291  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 14292  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 14293  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 14294  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 14295  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 14296  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 14297  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 14298  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 14299  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 14300  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 14301  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 14302  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 14303  -- ---------------------------------------------------------------------
 14304  import TGLExt.TheSelectionIsTheBallast
 14305  import TGLExt.SmoothMatrixCalculus
 14306  import TGLExt.TensorNullCone
 14307  import Mathlib.Analysis.SpecialFunctions.Trigonometric.ArctanDeriv
 14308  import Mathlib.Analysis.SpecialFunctions.Trigonometric.InverseDeriv
 14309  import Mathlib.Analysis.SpecialFunctions.Sqrt
 14310  
 14311  set_option autoImplicit false
 14312  set_option maxHeartbeats 1000000
 14313  namespace ChatgptAudit.AngularTensorCodec
 14314  open Matrix Set TGLExt ChatgptAudit
 14315  open scoped ContDiff
 14316  noncomputable section
 14317  
 14318  /-- A real component is mapped to an angle in the open first quadrant. -/
 14319  def encodeAngle (x : ℝ) : ℝ := (Real.arctan x + Real.pi / 2) / 2
 14320  
 14321  /-- The stored scalar is a probability, not the real component itself. -/
 14322  def encodeScalar (x : ℝ) : ℝ := Real.sin (encodeAngle x) ^ 2
 14323  
 14324  /-- Decoding explicitly consumes the canonical selection angle. -/
 14325  def decodeScalar (p : ℝ) : ℝ := Real.tan (2 * selectionAngle p - Real.pi / 2)
 14326  
 14327  theorem encode_angle_interior (x : ℝ) :
 14328      0 < encodeAngle x ∧ encodeAngle x < Real.pi / 2 := by
 14329    unfold encodeAngle
 14330    constructor <;> linarith [Real.neg_pi_div_two_lt_arctan x,
 14331      Real.arctan_lt_pi_div_two x, Real.pi_pos]
 14332  
 14333  theorem encode_scalar_interior (x : ℝ) :
 14334      0 < encodeScalar x ∧ encodeScalar x < 1 := by
 14335    obtain ⟨h0, h1⟩ := encode_angle_interior x
 14336    have hs : 0 < Real.sin (encodeAngle x) :=
 14337      Real.sin_pos_of_pos_of_lt_pi h0 (by linarith [Real.pi_pos])
 14338    have hc : 0 < Real.cos (encodeAngle x) :=
 14339      Real.cos_pos_of_mem_Ioo ⟨by linarith [Real.pi_pos], h1⟩
 14340    unfold encodeScalar
 14341    constructor
 14342    · positivity
 14343    · nlinarith [Real.sin_sq_add_cos_sq (encodeAngle x), sq_pos_of_pos hc]
 14344  
 14345  theorem selection_angle_on_encoded_scalar (x : ℝ) :
 14346      selectionAngle (encodeScalar x) = encodeAngle x := by
 14347    obtain ⟨h0, h1⟩ := encode_angle_interior x
 14348    have hs : 0 ≤ Real.sin (encodeAngle x) :=
 14349      le_of_lt (Real.sin_pos_of_pos_of_lt_pi h0 (by linarith [Real.pi_pos]))
 14350    unfold selectionAngle encodeScalar
 14351    rw [Real.sqrt_sq hs]
 14352    exact Real.arcsin_sin (by linarith [Real.pi_pos]) h1.le
 14353  
 14354  theorem decode_encode_scalar (x : ℝ) : decodeScalar (encodeScalar x) = x := by
 14355    unfold decodeScalar
 14356    rw [selection_angle_on_encoded_scalar]
 14357    have h : 2 * encodeAngle x - Real.pi / 2 = Real.arctan x := by
 14358      unfold encodeAngle
 14359      ring
 14360    rw [h, Real.tan_arctan]
 14361  
 14362  theorem selection_angle_interior {p : ℝ} (h0 : 0 < p) (h1 : p < 1) :
 14363      0 < selectionAngle p ∧ selectionAngle p < Real.pi / 2 := by
 14364    have hs : Real.sqrt p < 1 := by
 14365      nlinarith [Real.sq_sqrt h0.le, Real.sqrt_nonneg p]
 14366    exact ⟨Real.arcsin_pos.mpr (Real.sqrt_pos.mpr h0),
 14367      Real.arcsin_lt_pi_div_two.mpr hs⟩
 14368  
 14369  theorem decoded_argument_interior {p : ℝ} (h0 : 0 < p) (h1 : p < 1) :
 14370      -(Real.pi / 2) < 2 * selectionAngle p - Real.pi / 2 ∧
 14371      2 * selectionAngle p - Real.pi / 2 < Real.pi / 2 := by
 14372    obtain ⟨ha, hb⟩ := selection_angle_interior h0 h1
 14373    constructor <;> linarith
 14374  
 14375  theorem encode_angle_on_decoded_scalar {p : ℝ} (h0 : 0 < p) (h1 : p < 1) :
 14376      encodeAngle (decodeScalar p) = selectionAngle p := by
 14377    obtain ⟨ha, hb⟩ := decoded_argument_interior h0 h1
 14378    unfold encodeAngle decodeScalar
 14379    rw [Real.arctan_tan ha hb]
 14380    ring
 14381  
 14382  theorem encode_decode_scalar {p : ℝ} (h0 : 0 < p) (h1 : p < 1) :
 14383      encodeScalar (decodeScalar p) = p := by
 14384    unfold encodeScalar
 14385    rw [encode_angle_on_decoded_scalar h0 h1]
 14386    exact selection_angle_reflection h0.le h1.le
 14387  
 14388  theorem encode_scalar_injective : Function.Injective encodeScalar := by
 14389    intro x y h
 14390    simpa only [decode_encode_scalar] using congrArg decodeScalar h
 14391  
 14392  theorem decode_scalar_injective_on : Set.InjOn decodeScalar (Set.Ioo 0 1) := by
 14393    intro p hp q hq h
 14394    simpa only [encode_decode_scalar hp.1 hp.2, encode_decode_scalar hq.1 hq.2]
 14395      using congrArg encodeScalar h
 14396  
 14397  theorem encode_angle_smooth : ContDiff ℝ ∞ encodeAngle := by
 14398    unfold encodeAngle
 14399    exact (Real.contDiff_arctan.add contDiff_const).div_const 2
 14400  
 14401  theorem encode_scalar_smooth : ContDiff ℝ ∞ encodeScalar := by
 14402    exact encode_angle_smooth.sin.pow 2
 14403  
 14404  theorem selection_angle_smooth_at {p : ℝ} (h0 : 0 < p) (h1 : p < 1) :
 14405      ContDiffAt ℝ ∞ selectionAngle p := by
 14406    have hs : Real.sqrt p < 1 := by
 14407      nlinarith [Real.sq_sqrt h0.le, Real.sqrt_nonneg p]
 14408    have ha : Real.sqrt p ≠ -1 := by linarith [Real.sqrt_nonneg p]
 14409    have hb : Real.sqrt p ≠ 1 := ne_of_lt hs
 14410    exact (Real.contDiffAt_arcsin ha hb).comp p
 14411      (Real.contDiffAt_sqrt (ne_of_gt h0))
 14412  
 14413  theorem decode_scalar_smooth_at {p : ℝ} (h0 : 0 < p) (h1 : p < 1) :
 14414      ContDiffAt ℝ ∞ decodeScalar p := by
 14415    have hi : ContDiffAt ℝ ∞
 14416        (fun q => 2 * selectionAngle q - Real.pi / 2) p :=
 14417      (contDiffAt_const.mul (selection_angle_smooth_at h0 h1)).sub contDiffAt_const
 14418    have hc : Real.cos (2 * selectionAngle p - Real.pi / 2) ≠ 0 :=
 14419      ne_of_gt (Real.cos_pos_of_mem_Ioo (decoded_argument_interior h0 h1))
 14420    exact (Real.contDiffAt_tan.mpr hc).comp p hi
 14421  
 14422  theorem decode_scalar_smooth : ContDiffOn ℝ ∞ decodeScalar (Set.Ioo 0 1) := by
 14423    intro p hp
 14424    exact (decode_scalar_smooth_at hp.1 hp.2).contDiffWithinAt
 14425  
 14426  /-- Entrywise encoding applies to arbitrary real matrix sizes. -/
 14427  def encodeMatrix {m n : Type} (A : Matrix m n ℝ) : Matrix m n ℝ :=
 14428    fun i j => encodeScalar (A i j)
 14429  
 14430  def decodeMatrix {m n : Type} (P : Matrix m n ℝ) : Matrix m n ℝ :=
 14431    fun i j => decodeScalar (P i j)
 14432  
 14433  theorem decode_encode_matrix {m n : Type} (A : Matrix m n ℝ) :
 14434      decodeMatrix (encodeMatrix A) = A := by
 14435    funext i j
 14436    exact decode_encode_scalar (A i j)
 14437  
 14438  theorem encode_decode_matrix {m n : Type} (P : Matrix m n ℝ)
 14439      (hP : ∀ i j, 0 < P i j ∧ P i j < 1) :
 14440      encodeMatrix (decodeMatrix P) = P := by
 14441    funext i j
 14442    exact encode_decode_scalar (hP i j).1 (hP i j).2
 14443  
 14444  theorem encode_matrix_interior {m n : Type} (A : Matrix m n ℝ) :
 14445      ∀ i j, 0 < encodeMatrix A i j ∧ encodeMatrix A i j < 1 := by
 14446    intro i j
 14447    exact encode_scalar_interior (A i j)
 14448  
 14449  theorem encode_matrix_injective {m n : Type} :
 14450      Function.Injective (@encodeMatrix m n) := by
 14451    intro A B h
 14452    simpa only [decode_encode_matrix] using congrArg decodeMatrix h
 14453  
 14454  theorem encode_matrix_symmetric_iff {n : Type} (A : Matrix n n ℝ) :
 14455      (encodeMatrix A)ᵀ = encodeMatrix A ↔ Aᵀ = A := by
 14456    constructor
 14457    · intro h
 14458      apply encode_matrix_injective
 14459      exact h
 14460    · intro h
 14461      change encodeMatrix Aᵀ = encodeMatrix A
 14462      exact congrArg encodeMatrix h
 14463  
 14464  /-- Fields are encoded in the fixed coordinate chart used by the geometric kernel. -/
 14465  def encodeTensorField (g : TensorField4) : TensorField4 :=
 14466    fun x => encodeMatrix (g x)
 14467  
 14468  def decodeTensorField (P : TensorField4) : TensorField4 :=
 14469    fun x => decodeMatrix (P x)
 14470  
 14471  theorem decode_encode_tensor_field (g : TensorField4) :
 14472      decodeTensorField (encodeTensorField g) = g := by
 14473    funext x
 14474    exact decode_encode_matrix (g x)
 14475  
 14476  theorem encode_decode_tensor_field_on (U : Set Coordinate4) (P : TensorField4)
 14477      (hP : ∀ x ∈ U, ∀ i j, 0 < P x i j ∧ P x i j < 1) :
 14478      Set.EqOn (encodeTensorField (decodeTensorField P)) P U := by
 14479    intro x hx
 14480    exact encode_decode_matrix (P x) (hP x hx)
 14481  
 14482  theorem encode_tensor_field_interior (g : TensorField4) :
 14483      ∀ x i j, 0 < encodeTensorField g x i j ∧ encodeTensorField g x i j < 1 := by
 14484    intro x i j
 14485    exact encode_scalar_interior (g x i j)
 14486  
 14487  theorem encode_tensor_field_injective : Function.Injective encodeTensorField := by
 14488    intro g h heq
 14489    simpa only [decode_encode_tensor_field] using congrArg decodeTensorField heq
 14490  
 14491  theorem encode_tensor_field_smooth (U : Set Coordinate4) (g : TensorField4)
 14492      (hg : SmoothMatrixOn U g) : SmoothMatrixOn U (encodeTensorField g) := by
 14493    intro i j
 14494    exact encode_scalar_smooth.comp_contDiffOn (hg i j)
 14495  
 14496  theorem decode_tensor_field_smooth (U : Set Coordinate4) (P : TensorField4)
 14497      (hP : SmoothMatrixOn U P)
 14498      (hI : ∀ x ∈ U, ∀ i j, 0 < P x i j ∧ P x i j < 1) :
 14499      SmoothMatrixOn U (decodeTensorField P) := by
 14500    intro i j
 14501    exact decode_scalar_smooth.comp (hP i j) (fun x hx => hI x hx i j)
 14502  
 14503  /-- Only probabilities and their analytic certificates are stored. -/
 14504  structure ProbabilityFieldRecord (U : Set Coordinate4) where
 14505    probabilities : TensorField4
 14506    interior : ∀ x ∈ U, ∀ i j,
 14507      0 < probabilities x i j ∧ probabilities x i j < 1
 14508    smooth : SmoothMatrixOn U probabilities
 14509  
 14510  def decodeRecord {U : Set Coordinate4} (R : ProbabilityFieldRecord U) : TensorField4 :=
 14511    decodeTensorField R.probabilities
 14512  
 14513  theorem decoded_record_smooth {U : Set Coordinate4} (R : ProbabilityFieldRecord U) :
 14514      SmoothMatrixOn U (decodeRecord R) :=
 14515    decode_tensor_field_smooth U R.probabilities R.smooth R.interior
 14516  
 14517  theorem decoded_record_reencodes {U : Set Coordinate4} (R : ProbabilityFieldRecord U) :
 14518      Set.EqOn (encodeTensorField (decodeRecord R)) R.probabilities U :=
 14519    encode_decode_tensor_field_on U R.probabilities R.interior
 14520  
 14521  /-- This constructor certifies representability of a GIVEN field, not a measurement law. -/
 14522  def encodeFieldRecord (U : Set Coordinate4) (g : TensorField4)
 14523      (hg : SmoothMatrixOn U g) : ProbabilityFieldRecord U where
 14524    probabilities := encodeTensorField g
 14525    interior := fun x _ i j => encode_tensor_field_interior g x i j
 14526    smooth := encode_tensor_field_smooth U g hg
 14527  
 14528  theorem decode_encoded_record (U : Set Coordinate4) (g : TensorField4)
 14529      (hg : SmoothMatrixOn U g) : decodeRecord (encodeFieldRecord U g hg) = g :=
 14530    decode_encode_tensor_field g
 14531  
 14532  /-- Signature is an explicit certificate about decoded probabilities. No metric is stored. -/
 14533  structure LorentzProbabilityRecord (U : Set Coordinate4) where
 14534    data : ProbabilityFieldRecord U
 14535    lorentz : ∀ x ∈ U, LorentzByCongruence (decodeRecord data x)
 14536  
 14537  def encodeLorentzRecord (U : Set Coordinate4) (g : TensorField4)
 14538      (hg : SmoothMatrixOn U g) (hL : ∀ x ∈ U, LorentzByCongruence (g x)) :
 14539      LorentzProbabilityRecord U where
 14540    data := encodeFieldRecord U g hg
 14541    lorentz := by
 14542      intro x hx
 14543      rw [decode_encoded_record]
 14544      exact hL x hx
 14545  
 14546  theorem lorentz_record_decodes_smooth_metric {U : Set Coordinate4}
 14547      (R : LorentzProbabilityRecord U) :
 14548      SmoothMatrixOn U (decodeRecord R.data) ∧
 14549        ∀ x ∈ U, LorentzByCongruence (decodeRecord R.data x) :=
 14550    ⟨decoded_record_smooth R.data, R.lorentz⟩
 14551  
 14552  /-- Surjectivity onto all smooth Lorentz fields in this chart is representational only. -/
 14553  theorem every_smooth_lorentz_field_is_representable
 14554      (U : Set Coordinate4) (g : TensorField4) (hg : SmoothMatrixOn U g)
 14555      (hL : ∀ x ∈ U, LorentzByCongruence (g x)) :
 14556      ∃ R : LorentzProbabilityRecord U, decodeRecord R.data = g := by
 14557    exact ⟨encodeLorentzRecord U g hg hL, decode_encoded_record U g hg⟩
 14558  
 14559  theorem same_probabilities_same_decoded_field {U : Set Coordinate4}
 14560      (R S : ProbabilityFieldRecord U) (h : Set.EqOn R.probabilities S.probabilities U) :
 14561      Set.EqOn (decodeRecord R) (decodeRecord S) U := by
 14562    intro x hx
 14563    exact congrArg decodeMatrix (h hx)
 14564  
 14565  #print axioms encodeAngle
 14566  #print axioms encodeScalar
 14567  #print axioms decodeScalar
 14568  #print axioms encode_angle_interior
 14569  #print axioms encode_scalar_interior
 14570  #print axioms selection_angle_on_encoded_scalar
 14571  #print axioms decode_encode_scalar
 14572  #print axioms selection_angle_interior
 14573  #print axioms decoded_argument_interior
 14574  #print axioms encode_angle_on_decoded_scalar
 14575  #print axioms encode_decode_scalar
 14576  #print axioms encode_scalar_injective
 14577  #print axioms decode_scalar_injective_on
 14578  #print axioms encode_angle_smooth
 14579  #print axioms encode_scalar_smooth
 14580  #print axioms selection_angle_smooth_at
 14581  #print axioms decode_scalar_smooth_at
 14582  #print axioms decode_scalar_smooth
 14583  #print axioms encodeMatrix
 14584  #print axioms decodeMatrix
 14585  #print axioms decode_encode_matrix
 14586  #print axioms encode_decode_matrix
 14587  #print axioms encode_matrix_interior
 14588  #print axioms encode_matrix_injective
 14589  #print axioms encode_matrix_symmetric_iff
 14590  #print axioms encodeTensorField
 14591  #print axioms decodeTensorField
 14592  #print axioms decode_encode_tensor_field
 14593  #print axioms encode_decode_tensor_field_on
 14594  #print axioms encode_tensor_field_interior
 14595  #print axioms encode_tensor_field_injective
 14596  #print axioms encode_tensor_field_smooth
 14597  #print axioms decode_tensor_field_smooth
 14598  #print axioms ProbabilityFieldRecord
 14599  #print axioms decodeRecord
 14600  #print axioms decoded_record_smooth
 14601  #print axioms decoded_record_reencodes
 14602  #print axioms encodeFieldRecord
 14603  #print axioms decode_encoded_record
 14604  #print axioms LorentzProbabilityRecord
 14605  #print axioms encodeLorentzRecord
 14606  #print axioms lorentz_record_decodes_smooth_metric
 14607  #print axioms every_smooth_lorentz_field_is_representable
 14608  #print axioms same_probabilities_same_decoded_field
 14609  
 14610  end
 14611  end ChatgptAudit.AngularTensorCodec
 14612  ''',
 14613      "TGLExt/GeneralLinearizedGauge.lean":
 14614  r'''-- ---------------------------------------------------------------------
 14615  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 14616  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 14617  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 14618  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 14619  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 14620  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 14621  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 14622  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 14623  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 14624  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 14625  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 14626  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 14627  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 14628  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 14629  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 14630  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 14631  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 14632  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 14633  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 14634  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 14635  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 14636  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 14637  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 14638  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 14639  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 14640  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 14641  -- ---------------------------------------------------------------------
 14642  import TGLExt.ContinuumTT
 14643  import TGLExt.SmoothMatrixCalculus
 14644  
 14645  set_option autoImplicit false
 14646  set_option maxHeartbeats 2400000
 14647  
 14648  namespace ChatgptAudit.GeneralLinearized
 14649  
 14650  open TGLExt
 14651  open scoped BigOperators ContDiff
 14652  
 14653  noncomputable section
 14654  
 14655  abbrev Spacetime := Fin 4 → ℝ
 14656  abbrev TensorField := Fin 4 → Fin 4 → Spacetime → ℝ
 14657  abbrev CovectorField := Fin 4 → Spacetime → ℝ
 14658  
 14659  theorem pd_is_coordinate_partial (f : Spacetime → ℝ) (i : Fin 4) (x : Spacetime) :
 14660      pd i f x = coordinatePartial f x i := rfl
 14661  
 14662  theorem smooth_pd (f : Spacetime → ℝ) (hf : ContDiff ℝ ∞ f) (i : Fin 4) :
 14663      ContDiff ℝ ∞ (pd i f) := by
 14664    exact contDiffOn_univ.mp
 14665      (coordinatePartial_smooth Set.univ isOpen_univ f hf.contDiffOn i)
 14666  
 14667  theorem pd_add_smooth (f g : Spacetime → ℝ)
 14668      (hf : ContDiff ℝ ∞ f) (hg : ContDiff ℝ ∞ g) (i : Fin 4) :
 14669      pd i (fun x => f x + g x) = fun x => pd i f x + pd i g x := by
 14670    funext x
 14671    exact coordinatePartial_add f g x
 14672      (hf.differentiable (by simp) x) (hg.differentiable (by simp) x) i
 14673  
 14674  theorem pd_mul_const_smooth (f : Spacetime → ℝ)
 14675      (hf : ContDiff ℝ ∞ f) (c : ℝ) (i : Fin 4) :
 14676      pd i (fun x => c * f x) = fun x => c * pd i f x := by
 14677    funext x
 14678    simpa [pd, coordinatePartial] using
 14679      coordinatePartial_mul (fun _ : Spacetime => c) f x
 14680        (differentiableAt_const c) (hf.differentiable (by simp) x) i
 14681  
 14682  theorem pd_sum_smooth (F : Fin 4 → Spacetime → ℝ)
 14683      (hF : ∀ a, ContDiff ℝ ∞ (F a)) (i : Fin 4) :
 14684      pd i (fun x => ∑ a, F a x) = fun x => ∑ a, pd i (F a) x := by
 14685    funext x
 14686    exact coordinatePartial_sum F x (fun a => (hF a).differentiable (by simp) x) i
 14687  
 14688  theorem pd_commute_smooth (f : Spacetime → ℝ) (hf : ContDiff ℝ ∞ f)
 14689      (i j : Fin 4) :
 14690      pd i (pd j f) = pd j (pd i f) := by
 14691    funext x
 14692    exact coordinate_partials_commute f x hf.contDiffAt i j
 14693  
 14694  theorem pd_pd_add_smooth (f g : Spacetime → ℝ)
 14695      (hf : ContDiff ℝ ∞ f) (hg : ContDiff ℝ ∞ g) (i j : Fin 4) :
 14696      pd i (pd j (fun x => f x + g x)) =
 14697        fun x => pd i (pd j f) x + pd i (pd j g) x := by
 14698    rw [pd_add_smooth f g hf hg j,
 14699      pd_add_smooth (pd j f) (pd j g) (smooth_pd f hf j) (smooth_pd g hg j) i]
 14700  
 14701  theorem pd_pd_mul_const_smooth (f : Spacetime → ℝ)
 14702      (hf : ContDiff ℝ ∞ f) (c : ℝ) (i j : Fin 4) :
 14703      pd i (pd j (fun x => c * f x)) = fun x => c * pd i (pd j f) x := by
 14704    rw [pd_mul_const_smooth f hf c j,
 14705      pd_mul_const_smooth (pd j f) (smooth_pd f hf j) c i]
 14706  
 14707  theorem pd_pd_sum_smooth (F : Fin 4 → Spacetime → ℝ)
 14708      (hF : ∀ a, ContDiff ℝ ∞ (F a)) (i j : Fin 4) :
 14709      pd i (pd j (fun x => ∑ a, F a x)) =
 14710        fun x => ∑ a, pd i (pd j (F a)) x := by
 14711    rw [pd_sum_smooth F hF j,
 14712      pd_sum_smooth (fun a => pd j (F a)) (fun a => smooth_pd (F a) (hF a) j) i]
 14713  
 14714  def gaugeField (ξ : CovectorField) : TensorField :=
 14715    fun μ ν x => pd μ (ξ ν) x + pd ν (ξ μ) x
 14716  
 14717  theorem gauge_field_smooth (ξ : CovectorField)
 14718      (hξ : ∀ a, ContDiff ℝ ∞ (ξ a)) (μ ν : Fin 4) :
 14719      ContDiff ℝ ∞ (gaugeField ξ μ ν) :=
 14720    (smooth_pd (ξ ν) (hξ ν) μ).add (smooth_pd (ξ μ) (hξ μ) ν)
 14721  
 14722  theorem gauge_field_symmetric (ξ : CovectorField) (μ ν : Fin 4) :
 14723      gaugeField ξ μ ν = gaugeField ξ ν μ := by
 14724    funext x
 14725    exact add_comm _ _
 14726  
 14727  theorem linRicci_as_sum (h : TensorField)
 14728      (hh : ∀ μ ν, ContDiff ℝ ∞ (h μ ν)) (μ ν : Fin 4) (x : Spacetime) :
 14729      linRicci h μ ν x =
 14730        (∑ a : Fin 4, etaDiag a *
 14731          (pd a (pd μ (h a ν)) x + pd a (pd ν (h a μ)) x
 14732            - pd a (pd a (h μ ν)) x - pd μ (pd ν (h a a)) x)) / 2 := by
 14733    unfold linRicci
 14734    rw [pd_pd_sum_smooth (fun a y => etaDiag a * h a a y)
 14735      (fun a => contDiff_const.mul (hh a a)) μ ν]
 14736    simp only [pd_pd_mul_const_smooth _ (hh _ _) _ μ ν]
 14737    simp only [mul_sub, Finset.sum_sub_distrib]
 14738    ring
 14739  
 14740  
 14741  theorem pd_triple_cycle_smooth (f : Spacetime → ℝ) (hf : ContDiff ℝ ∞ f)
 14742      (a b c : Fin 4) :
 14743      pd a (pd b (pd c f)) = pd b (pd c (pd a f)) := by
 14744    rw [pd_commute_smooth (pd c f) (smooth_pd f hf c) a b,
 14745      pd_commute_smooth f hf a c]
 14746  
 14747  theorem gauge_second_derivative (ξ : CovectorField)
 14748      (hξ : ∀ a, ContDiff ℝ ∞ (ξ a)) (i j μ ν : Fin 4) (x : Spacetime) :
 14749      pd i (pd j (gaugeField ξ μ ν)) x =
 14750        pd i (pd j (pd μ (ξ ν))) x + pd i (pd j (pd ν (ξ μ))) x := by
 14751    exact congrFun (pd_pd_add_smooth _ _
 14752      (smooth_pd (ξ ν) (hξ ν) μ) (smooth_pd (ξ μ) (hξ μ) ν) i j) x
 14753  
 14754  theorem linRicci_pure_gauge_zero (ξ : CovectorField)
 14755      (hξ : ∀ a, ContDiff ℝ ∞ (ξ a)) (μ ν : Fin 4) (x : Spacetime) :
 14756      linRicci (gaugeField ξ) μ ν x = 0 := by
 14757    rw [linRicci_as_sum (gaugeField ξ) (gauge_field_smooth ξ hξ) μ ν x]
 14758    have hterm (a : Fin 4) :
 14759        pd a (pd μ (gaugeField ξ a ν)) x + pd a (pd ν (gaugeField ξ a μ)) x
 14760          - pd a (pd a (gaugeField ξ μ ν)) x
 14761          - pd μ (pd ν (gaugeField ξ a a)) x = 0 := by
 14762      simp only [gauge_second_derivative ξ hξ]
 14763      have e1 := congrFun
 14764        (congrArg (pd a) (pd_commute_smooth (ξ ν) (hξ ν) μ a)) x
 14765      have e2 := congrFun
 14766        (congrArg (pd a) (pd_commute_smooth (ξ μ) (hξ μ) ν a)) x
 14767      have e3 := congrFun (pd_triple_cycle_smooth (ξ a) (hξ a) a μ ν) x
 14768      have e4 : pd a (pd ν (pd μ (ξ a))) x = pd μ (pd ν (pd a (ξ a))) x := by
 14769        calc
 14770          _ = pd ν (pd μ (pd a (ξ a))) x :=
 14771            congrFun (pd_triple_cycle_smooth (ξ a) (hξ a) a ν μ) x
 14772          _ = _ := congrFun
 14773            (pd_commute_smooth (pd a (ξ a)) (smooth_pd (ξ a) (hξ a) a) ν μ) x
 14774      rw [e1, e2, e3, e4]
 14775      ring
 14776    simp only [hterm, mul_zero, Finset.sum_const_zero, zero_div]
 14777  
 14778  theorem linRicci_add_smooth (h k : TensorField)
 14779      (hh : ∀ μ ν, ContDiff ℝ ∞ (h μ ν))
 14780      (hk : ∀ μ ν, ContDiff ℝ ∞ (k μ ν)) (μ ν : Fin 4) (x : Spacetime) :
 14781      linRicci (fun a b y => h a b y + k a b y) μ ν x =
 14782        linRicci h μ ν x + linRicci k μ ν x := by
 14783    rw [linRicci_as_sum _ (fun a b => (hh a b).add (hk a b)) μ ν x,
 14784      linRicci_as_sum h hh μ ν x, linRicci_as_sum k hk μ ν x]
 14785    simp only [pd_pd_add_smooth _ _ (hh _ _) (hk _ _)]
 14786    simp only [mul_add, mul_sub, Finset.sum_add_distrib, Finset.sum_sub_distrib]
 14787    ring
 14788  
 14789  def gaugeShift (h : TensorField) (ξ : CovectorField) : TensorField :=
 14790    fun μ ν x => h μ ν x + gaugeField ξ μ ν x
 14791  
 14792  theorem general_smooth_gauge_invariance (h : TensorField) (ξ : CovectorField)
 14793      (hh : ∀ μ ν, ContDiff ℝ ∞ (h μ ν))
 14794      (hξ : ∀ a, ContDiff ℝ ∞ (ξ a)) (μ ν : Fin 4) (x : Spacetime) :
 14795      linRicci (gaugeShift h ξ) μ ν x = linRicci h μ ν x := by
 14796    unfold gaugeShift
 14797    rw [linRicci_add_smooth h (gaugeField ξ) hh (gauge_field_smooth ξ hξ) μ ν x,
 14798      linRicci_pure_gauge_zero ξ hξ μ ν x, add_zero]
 14799  
 14800  
 14801  def linScalar (h : TensorField) (x : Spacetime) : ℝ :=
 14802    ∑ a : Fin 4, etaDiag a * linRicci h a a x
 14803  
 14804  def linEinstein (h : TensorField) (μ ν : Fin 4) (x : Spacetime) : ℝ :=
 14805    linRicci h μ ν x - (if μ = ν then etaDiag μ else 0) * linScalar h x / 2
 14806  
 14807  theorem general_smooth_scalar_gauge_invariance (h : TensorField) (ξ : CovectorField)
 14808      (hh : ∀ μ ν, ContDiff ℝ ∞ (h μ ν))
 14809      (hξ : ∀ a, ContDiff ℝ ∞ (ξ a)) (x : Spacetime) :
 14810      linScalar (gaugeShift h ξ) x = linScalar h x := by
 14811    simp only [linScalar, general_smooth_gauge_invariance h ξ hh hξ]
 14812  
 14813  theorem general_smooth_einstein_gauge_invariance (h : TensorField) (ξ : CovectorField)
 14814      (hh : ∀ μ ν, ContDiff ℝ ∞ (h μ ν))
 14815      (hξ : ∀ a, ContDiff ℝ ∞ (ξ a)) (μ ν : Fin 4) (x : Spacetime) :
 14816      linEinstein (gaugeShift h ξ) μ ν x = linEinstein h μ ν x := by
 14817    simp only [linEinstein, general_smooth_gauge_invariance h ξ hh hξ,
 14818      general_smooth_scalar_gauge_invariance h ξ hh hξ]
 14819  
 14820  theorem general_smooth_gauge_preserves_vacuum (h : TensorField) (ξ : CovectorField)
 14821      (hh : ∀ μ ν, ContDiff ℝ ∞ (h μ ν))
 14822      (hξ : ∀ a, ContDiff ℝ ∞ (ξ a)) :
 14823      (∀ μ ν x, linRicci (gaugeShift h ξ) μ ν x = 0) ↔
 14824        (∀ μ ν x, linRicci h μ ν x = 0) := by
 14825    simp only [general_smooth_gauge_invariance h ξ hh hξ]
 14826  
 14827  #print axioms Spacetime
 14828  #print axioms TensorField
 14829  #print axioms CovectorField
 14830  #print axioms pd_is_coordinate_partial
 14831  #print axioms smooth_pd
 14832  #print axioms pd_add_smooth
 14833  #print axioms pd_mul_const_smooth
 14834  #print axioms pd_sum_smooth
 14835  #print axioms pd_commute_smooth
 14836  #print axioms pd_pd_add_smooth
 14837  #print axioms pd_pd_mul_const_smooth
 14838  #print axioms pd_pd_sum_smooth
 14839  #print axioms gaugeField
 14840  #print axioms gauge_field_smooth
 14841  #print axioms gauge_field_symmetric
 14842  #print axioms linRicci_as_sum
 14843  #print axioms pd_triple_cycle_smooth
 14844  #print axioms gauge_second_derivative
 14845  #print axioms linRicci_pure_gauge_zero
 14846  #print axioms linRicci_add_smooth
 14847  #print axioms gaugeShift
 14848  #print axioms general_smooth_gauge_invariance
 14849  #print axioms linScalar
 14850  #print axioms linEinstein
 14851  #print axioms general_smooth_scalar_gauge_invariance
 14852  #print axioms general_smooth_einstein_gauge_invariance
 14853  #print axioms general_smooth_gauge_preserves_vacuum
 14854  
 14855  end
 14856  end ChatgptAudit.GeneralLinearized
 14857  ''',
 14858      "TGLExt/FisherInformationTensor.lean":
 14859  r'''-- ---------------------------------------------------------------------
 14860  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 14861  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 14862  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 14863  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 14864  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 14865  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 14866  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 14867  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 14868  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 14869  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 14870  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 14871  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 14872  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 14873  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 14874  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 14875  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 14876  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 14877  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 14878  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 14879  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 14880  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 14881  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 14882  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 14883  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 14884  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 14885  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 14886  -- ---------------------------------------------------------------------
 14887  import TGLExt.ScalarStressConservation
 14888  import TGLExt.MicroscopicClausiusBridge
 14889  
 14890  set_option autoImplicit false
 14891  set_option maxHeartbeats 8000000
 14892  namespace ChatgptAudit.FisherField
 14893  open Matrix Filter Topology Set ChatgptAudit.Coherent023 ChatgptAudit.Micro021
 14894  open scoped ContDiff
 14895  noncomputable section
 14896  variable {ι : Type} [Fintype ι]
 14897  
 14898  /-- Information tensor; no Lorentzian metric is asserted. -/
 14899  def fisherTensorAt (p : ι → ℝ) (dp : ι → Coordinate4) : Tensor4 :=
 14900    ∑ i, (p i)⁻¹ • Matrix.vecMulVec (dp i) (dp i)
 14901  
 14902  /-- Actual coordinate differential of the probability field. -/
 14903  def probabilityDifferential (P : Coordinate4 → ι → ℝ) (x : Coordinate4) (i : ι) : Coordinate4 :=
 14904    potentialCovector (fun y => P y i) x
 14905  
 14906  def directionalVariation (P : Coordinate4 → ι → ℝ) (x v : Coordinate4) : ι → ℝ :=
 14907    fun i => covectorRead (probabilityDifferential P x i) v
 14908  
 14909  def fisherTensorField (P : Coordinate4 → ι → ℝ) : TensorField4 :=
 14910    fun x => fisherTensorAt (P x) (probabilityDifferential P x)
 14911  
 14912  theorem fisher_tensor_entries (p : ι → ℝ) (dp : ι → Coordinate4) (a b : Fin 4) :
 14913      fisherTensorAt p dp a b = ∑ i, dp i a * dp i b / p i := by
 14914    simp only [fisherTensorAt, Matrix.sum_apply, Matrix.smul_apply, Matrix.vecMulVec,
 14915      Matrix.of_apply, smul_eq_mul]
 14916    apply Finset.sum_congr rfl
 14917    intro i _
 14918    ring
 14919  
 14920  theorem fisher_tensor_symmetric (p : ι → ℝ) (dp : ι → Coordinate4) :
 14921      (fisherTensorAt p dp)ᵀ = fisherTensorAt p dp := by
 14922    simp only [fisherTensorAt, Matrix.transpose_sum, Matrix.transpose_smul, outer_tensor_symmetric]
 14923  
 14924  theorem fisher_tensor_directional (p : ι → ℝ) (dp : ι → Coordinate4) (v : Coordinate4) :
 14925      tensorQuad (fisherTensorAt p dp) v =
 14926        diagonalFisher p (fun i => covectorRead (dp i) v) := by
 14927    simp only [fisherTensorAt, tensorQuad, Matrix.sum_mulVec, dotProduct_sum,
 14928      Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul]
 14929    change (∑ i, (p i)⁻¹ * tensorQuad (Matrix.vecMulVec (dp i) (dp i)) v) = _
 14930    simp only [outer_tensor_quad, diagonalFisher]
 14931    apply Finset.sum_congr rfl
 14932    intro i _
 14933    ring
 14934  
 14935  theorem fisher_tensor_nonnegative (p : ι → ℝ) (dp : ι → Coordinate4)
 14936      (hp : ∀ i, 0 < p i) (v : Coordinate4) :
 14937      0 ≤ tensorQuad (fisherTensorAt p dp) v := by
 14938    rw [fisher_tensor_directional]
 14939    exact diagonal_fisher_nonneg _ _ hp
 14940  
 14941  theorem fisher_tensor_null_iff (p : ι → ℝ) (dp : ι → Coordinate4)
 14942      (hp : ∀ i, 0 < p i) (v : Coordinate4) :
 14943      tensorQuad (fisherTensorAt p dp) v = 0 ↔
 14944        (fun i => covectorRead (dp i) v) = 0 := by
 14945    rw [fisher_tensor_directional]
 14946    exact diagonal_fisher_zero_iff _ _ hp
 14947  
 14948  theorem fisher_tensor_positive_iff (p : ι → ℝ) (dp : ι → Coordinate4)
 14949      (hp : ∀ i, 0 < p i) (v : Coordinate4) :
 14950      0 < tensorQuad (fisherTensorAt p dp) v ↔
 14951        (fun i => covectorRead (dp i) v) ≠ 0 := by
 14952    rw [fisher_tensor_directional]
 14953    exact diagonal_fisher_pos_iff _ _ hp
 14954  
 14955  theorem fisher_field_entries (P : Coordinate4 → ι → ℝ) (x : Coordinate4) (a b : Fin 4) :
 14956      fisherTensorField P x a b =
 14957        ∑ i, coordinatePartial (fun y => P y i) x a *
 14958          coordinatePartial (fun y => P y i) x b / P x i :=
 14959    fisher_tensor_entries _ _ a b
 14960  
 14961  theorem fisher_field_symmetric (P : Coordinate4 → ι → ℝ) (x : Coordinate4) :
 14962      (fisherTensorField P x)ᵀ = fisherTensorField P x :=
 14963    fisher_tensor_symmetric _ _
 14964  
 14965  theorem fisher_field_directional (P : Coordinate4 → ι → ℝ) (x v : Coordinate4) :
 14966      tensorQuad (fisherTensorField P x) v =
 14967        diagonalFisher (P x) (directionalVariation P x v) :=
 14968    fisher_tensor_directional _ _ v
 14969  
 14970  theorem fisher_field_nonnegative (P : Coordinate4 → ι → ℝ) (x : Coordinate4)
 14971      (hp : ∀ i, 0 < P x i) (v : Coordinate4) :
 14972      0 ≤ tensorQuad (fisherTensorField P x) v :=
 14973    fisher_tensor_nonnegative _ _ hp v
 14974  
 14975  omit [Fintype ι] in
 14976  theorem directional_variation_fderiv (P : Coordinate4 → ι → ℝ)
 14977      (x v : Coordinate4) (i : ι) :
 14978      directionalVariation P x v i = fderiv ℝ (fun y => P y i) x v := by
 14979    rw [← scalarAlong_eq_fderiv (fun _ => v) (fun y => P y i) x]
 14980    simp only [directionalVariation, probabilityDifferential, potentialCovector,
 14981      covectorRead, dotProduct, scalarAlong]
 14982    apply Finset.sum_congr rfl
 14983    intro a _
 14984    ring
 14985  
 14986  theorem fisher_field_smooth (U : Set Coordinate4) (hU : IsOpen U)
 14987      (P : Coordinate4 → ι → ℝ) (hP : ∀ i, ContDiffOn ℝ ∞ (fun x => P x i) U)
 14988      (hp : ∀ x ∈ U, ∀ i, 0 < P x i) :
 14989      SmoothMatrixOn U (fisherTensorField P) := by
 14990    intro a b
 14991    simp only [fisher_field_entries]
 14992    apply ContDiffOn.sum
 14993    intro i _
 14994    exact ((coordinatePartial_smooth U hU _ (hP i) a).mul
 14995      (coordinatePartial_smooth U hU _ (hP i) b)).div (hP i)
 14996        (fun x hx => ne_of_gt (hp x hx i))
 14997  
 14998  theorem probability_line_derivative (x v : Coordinate4) (t : ℝ) :
 14999      HasDerivAt (fun s : ℝ => x + s • v) v t := by
 15000    simpa using ((hasDerivAt_id t).smul_const v).const_add x
 15001  
 15002  theorem probability_line_eventually (U : Set Coordinate4) (hU : IsOpen U)
 15003      (x v : Coordinate4) (hx : x ∈ U) :
 15004      ∀ᶠ t in 𝓝 (0 : ℝ), x + t • v ∈ U := by
 15005    have hc := (probability_line_derivative x v 0).continuousAt
 15006    exact hc.eventually (hU.mem_nhds (by simpa using hx))
 15007  
 15008  omit [Fintype ι] in
 15009  theorem probability_weights_derivative (U : Set Coordinate4) (hU : IsOpen U)
 15010      (P : Coordinate4 → ι → ℝ) (hP : ∀ i, ContDiffOn ℝ ∞ (fun x => P x i) U)
 15011      (x v : Coordinate4) (t : ℝ) (ht : x + t • v ∈ U) (i : ι) :
 15012      HasDerivAt (fun s => P (x + s • v) i) (directionalVariation P (x + t • v) v i) t := by
 15013    rw [directional_variation_fderiv]
 15014    exact ((hP i).differentiableOn (by simp)).differentiableAt
 15015      (hU.mem_nhds ht) |>.hasFDerivAt.comp_hasDerivAt t (probability_line_derivative x v t)
 15016  
 15017  omit [Fintype ι] in
 15018  theorem directional_variation_continuous (U : Set Coordinate4) (hU : IsOpen U)
 15019      (P : Coordinate4 → ι → ℝ) (hP : ∀ i, ContDiffOn ℝ ∞ (fun x => P x i) U)
 15020      (x v : Coordinate4) (hx : x ∈ U) (i : ι) :
 15021      ContinuousAt (fun t : ℝ => directionalVariation P (x + t • v) v i) 0 := by
 15022    have hd : ContDiffOn ℝ ∞ (fun y => directionalVariation P y v i) U := by
 15023      simp only [directionalVariation, probabilityDifferential, potentialCovector,
 15024        covectorRead, dotProduct]
 15025      apply ContDiffOn.sum
 15026      intro a _
 15027      exact (coordinatePartial_smooth U hU _ (hP i) a).mul contDiffOn_const
 15028    have hc : ContinuousAt (fun y => directionalVariation P y v i) (x + (0 : ℝ) • v) := by
 15029      simpa using hd.continuousOn.continuousAt (hU.mem_nhds hx)
 15030    exact ContinuousAt.comp (f := fun t : ℝ => x + t • v)
 15031      (g := fun y => directionalVariation P y v i) hc
 15032      (probability_line_derivative x v 0).continuousAt
 15033  
 15034  /-- Affine spacetime sampling of P; no modular-flow identification. -/
 15035  def probabilityFieldCurve (U : Set Coordinate4) (hU : IsOpen U)
 15036      (P : Coordinate4 → ι → ℝ) (hP : ∀ i, ContDiffOn ℝ ∞ (fun x => P x i) U)
 15037      (htrace : ∀ y, ∑ i, P y i = 1) (x v : Coordinate4) (hx : x ∈ U) :
 15038      DiagonalStateCurve (P x) where
 15039    weights := fun t => P (x + t • v)
 15040    tangent := fun t => directionalVariation P (x + t • v) v
 15041    at_zero := by intro i; simp
 15042    trace_one := fun t => htrace _
 15043    derivative_zero := by
 15044      intro i
 15045      simpa using probability_weights_derivative U hU P hP x v 0 (by simpa using hx) i
 15046    derivative_past := by
 15047      filter_upwards [(probability_line_eventually U hU x v hx).filter_mono nhdsWithin_le_nhds]
 15048        with t ht
 15049      exact probability_weights_derivative U hU P hP x v t ht
 15050    tangent_continuous := directional_variation_continuous U hU P hP x v hx
 15051  
 15052  theorem probability_field_curve_tangent (U : Set Coordinate4) (hU : IsOpen U)
 15053      (P : Coordinate4 → ι → ℝ) (hP : ∀ i, ContDiffOn ℝ ∞ (fun x => P x i) U)
 15054      (htrace : ∀ y, ∑ i, P y i = 1) (x v : Coordinate4) (hx : x ∈ U) :
````
