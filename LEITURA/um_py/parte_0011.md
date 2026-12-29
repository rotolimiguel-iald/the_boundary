<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 11 de 484 · reading edition, part 11 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 11.269 a 12.424 do um.py; bytes [796927, 868775) da fonte (o original exato desta faixa: `curl -L -r 796927-868774 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0010.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0012.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0011.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 11269      simpa only [Matrix.mul_apply,Finset.sum_apply,Pi.smul_apply,smul_eq_mul] using congrFun (congrFun hl i) k |>.symm
 11270    rw [he,Matrix.det_updateRow_sum]
 11271    rfl
 11272  
 11273  theorem determinant_first_variation (g h : Tensor4) (hg : IsUnit g) :
 11274      HasDerivAt (fun t : ℝ => (g+t • h).det) (g.det*(h*g⁻¹).trace) 0 := by
 11275    convert! determinant_row_first_variation g h using 1
 11276    simp only [determinant_row_replacement g h hg,Matrix.trace,Matrix.diag,←Finset.sum_mul]
 11277    ring
 11278  
 11279  theorem absolute_determinant_first_variation (g h : Tensor4) (hg : IsUnit g) :
 11280      HasDerivAt (fun t : ℝ => |(g+t • h).det|) (|g.det| * (h*g⁻¹).trace) 0 := by
 11281    have hd := determinant_first_variation g h hg
 11282    have hn : g.det ≠ 0 := (g.isUnit_iff_isUnit_det.mp hg).ne_zero
 11283    rcases lt_or_gt_of_ne hn with hn | hn
 11284    · have H := (hasDerivAt_abs_neg hn).comp_of_eq 0 hd (by simp)
 11285      simpa only [Function.comp_def,abs_of_neg hn,neg_one_mul,neg_mul,one_mul] using H
 11286    · have H := (hasDerivAt_abs_pos hn).comp_of_eq 0 hd (by simp)
 11287      simpa only [Function.comp_def,abs_of_pos hn,one_mul] using H
 11288  
 11289  theorem metric_volume_first_variation (g h : Tensor4) (hg : IsUnit g) :
 11290      HasDerivAt (fun t : ℝ => metricVolumeDensity (g+t • h))
 11291        (metricVolumeDensity g/2*(h*g⁻¹).trace) 0 := by
 11292    have hn : |g.det| ≠ 0 := abs_ne_zero.mpr (g.isUnit_iff_isUnit_det.mp hg).ne_zero
 11293    have H := (absolute_determinant_first_variation g h hg).sqrt (by simpa using hn)
 11294    have hs : Real.sqrt |g.det| ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (abs_pos.mpr (g.isUnit_iff_isUnit_det.mp hg).ne_zero))
 11295    convert! H using 1
 11296    simp only [zero_smul,add_zero,metricVolumeDensity]
 11297    field_simp
 11298    rw [Real.sq_sqrt (abs_nonneg g.det)]
 11299    ring
 11300  
 11301  theorem quadratic_inverse_first_variation (g h : Tensor4) (w : Coordinate4) (hg : IsUnit g) :
 11302      HasDerivAt (fun t : ℝ => tensorQuad (g+t • h)⁻¹ w)
 11303        (-tensorQuad (g⁻¹*h*g⁻¹) w) 0 := by
 11304    have hi := matrix_inverse_first_variation g h hg
 11305    have H := HasDerivAt.fun_sum fun i (_ : i∈(Finset.univ : Finset (Fin 4))) =>
 11306      (HasDerivAt.fun_sum fun j (_ : j∈(Finset.univ : Finset (Fin 4))) =>
 11307        (((hasDerivAt_pi.mp (hasDerivAt_pi.mp hi i)) j).mul_const (w j))).const_mul (w i)
 11308    convert! H using 1
 11309    simp only [tensorQuad,Matrix.mulVec,dotProduct,Matrix.neg_apply,neg_mul,
 11310      Finset.sum_neg_distrib,mul_neg]
 11311  
 11312  def scalarMatterDensity {J : Type} [Fintype J] (g : Tensor4) (w : J → Coordinate4) (c : J → ℝ) : ℝ :=
 11313    metricVolumeDensity g/2 * ∑ j, c j * tensorQuad g⁻¹ (w j)
 11314  
 11315  theorem scalar_density_raw_first_variation {J : Type} [Fintype J]
 11316      (g h : Tensor4) (w : J → Coordinate4) (c : J → ℝ) (hg : IsUnit g) :
 11317      HasDerivAt (fun t : ℝ => scalarMatterDensity (g+t • h) w c)
 11318        (metricVolumeDensity g/2*((h*g⁻¹).trace/2*∑ j, c j*tensorQuad g⁻¹ (w j))-
 11319          metricVolumeDensity g/2*∑ j, c j*tensorQuad (g⁻¹*h*g⁻¹) (w j)) 0 := by
 11320    have Hv := (metric_volume_first_variation g h hg).div_const 2
 11321    have Hq := HasDerivAt.fun_sum fun j (_ : j∈(Finset.univ : Finset J)) =>
 11322      (quadratic_inverse_first_variation g h (w j) hg).const_mul (c j)
 11323    convert! Hv.mul Hq using 1
 11324    simp only [zero_smul,add_zero,mul_neg,Finset.sum_neg_distrib]
 11325    ring
 11326  
 11327  def scalarMatterStress {J : Type} [Fintype J] (g : Tensor4) (w : J → Coordinate4) (c : J → ℝ) : Tensor4 :=
 11328    finiteCovectorStressField (fun _ => g) (fun _ => g⁻¹) (fun j _ => w j) (fun _ => 1) c 0
 11329  
 11330  theorem scalar_matter_stress_formula {J : Type} [Fintype J]
 11331      (g : Tensor4) (w : J → Coordinate4) (c : J → ℝ) :
 11332      scalarMatterStress g w c =
 11333        ∑ j, c j • (Matrix.vecMulVec (w j) (w j)-(tensorQuad g⁻¹ (w j)/2) • g) := by
 11334    simp only [scalarMatterStress,finiteCovectorStressField,covectorStressField,covectorStress,one_smul]
 11335  
 11336  theorem quadratic_trace_outer (A : Tensor4) (w : Coordinate4) :
 11337      (A*Matrix.vecMulVec w w).trace=tensorQuad A w := by
 11338    rw [Matrix.mul_vecMulVec,Matrix.trace_vecMulVec,dotProduct_comm]
 11339    rfl
 11340  
 11341  theorem stress_trace_variation {J : Type} [Fintype J]
 11342      (g h : Tensor4) (w : J → Coordinate4) (c : J → ℝ) (hg : IsUnit g) :
 11343      ((g⁻¹*h*g⁻¹)*scalarMatterStress g w c).trace =
 11344        (∑ j, c j*tensorQuad (g⁻¹*h*g⁻¹) (w j))-
 11345          (h*g⁻¹).trace/2*(∑ j, c j*tensorQuad g⁻¹ (w j)) := by
 11346    have hl : g⁻¹*h*g⁻¹*g=g⁻¹*h := by
 11347      rw [Matrix.mul_assoc (g⁻¹*h),Matrix.nonsing_inv_mul _ (g.isUnit_iff_isUnit_det.mp hg),Matrix.mul_one]
 11348    rw [scalar_matter_stress_formula,Matrix.mul_sum,Matrix.trace_sum]
 11349    simp only [Matrix.mul_smul,Matrix.trace_smul,Matrix.mul_sub,Matrix.trace_sub,
 11350      quadratic_trace_outer,hl,Matrix.trace_mul_comm g⁻¹ h,smul_eq_mul]
 11351    rw [Finset.mul_sum,←Finset.sum_sub_distrib]
 11352    apply Finset.sum_congr rfl
 11353    intro j _
 11354    ring
 11355  
 11356  theorem scalar_matter_density_first_variation {J : Type} [Fintype J]
 11357      (g h : Tensor4) (w : J → Coordinate4) (c : J → ℝ) (hg : IsUnit g) :
 11358      HasDerivAt (fun t : ℝ => scalarMatterDensity (g+t • h) w c)
 11359        (-metricVolumeDensity g/2*((g⁻¹*h*g⁻¹)*scalarMatterStress g w c).trace) 0 := by
 11360    convert! scalar_density_raw_first_variation g h w c hg using 1
 11361    rw [stress_trace_variation g h w c hg]
 11362    ring
 11363  
 11364  theorem scalar_matter_density_raised_trace {J : Type} [Fintype J]
 11365      (g h : Tensor4) (w : J → Coordinate4) (c : J → ℝ) (hg : IsUnit g) :
 11366      HasDerivAt (fun t : ℝ => scalarMatterDensity (g+t • h) w c)
 11367        (-metricVolumeDensity g/2*(h*(g⁻¹*scalarMatterStress g w c*g⁻¹)).trace) 0 := by
 11368    convert! scalar_matter_density_first_variation g h w c hg using 1
 11369    congr 1
 11370    simpa only [Matrix.mul_assoc] using
 11371      (Matrix.trace_mul_comm (h*g⁻¹*scalarMatterStress g w c) g⁻¹)
 11372  
 11373  theorem symmetric_trace_pairing (h R : Tensor4) (hh : hᵀ=h) :
 11374      (h*R).trace=∑ i : Fin 4, ∑ j : Fin 4, R i j*h i j := by
 11375    simp only [Matrix.trace,Matrix.diag,Matrix.mul_apply]
 11376    rw [Finset.sum_comm]
 11377    apply Finset.sum_congr rfl
 11378    intro i _
 11379    apply Finset.sum_congr rfl
 11380    intro j _
 11381    have hs : h j i=h i j := congrFun (congrFun hh i) j
 11382    rw [hs,mul_comm]
 11383  
 11384  theorem scalar_matter_density_covariant_variation {J : Type} [Fintype J]
 11385      (g h : Tensor4) (w : J → Coordinate4) (c : J → ℝ) (hg : IsUnit g) (hh : hᵀ=h) :
 11386      HasDerivAt (fun t : ℝ => scalarMatterDensity (g+t • h) w c)
 11387        (-metricVolumeDensity g/2*(∑ a : Fin 4, ∑ b : Fin 4,
 11388          (g⁻¹*scalarMatterStress g w c*g⁻¹) a b*h a b)) 0 := by
 11389    simpa only [symmetric_trace_pairing h _ hh] using
 11390      scalar_matter_density_raised_trace g h w c hg
 11391  
 11392  theorem scalar_stress_equals_finite_field {J : Type} [Fintype J]
 11393      (g : TensorField4) (w : J → CovectorField4) (c : J → ℝ) (x : Coordinate4) :
 11394      scalarMatterStress (g x) (fun j => w j x) c=
 11395        finiteCovectorStressField g (fun y => (g y)⁻¹) w (fun _ => 1) c x := rfl
 11396  
 11397  theorem gibbs_scalar_coupling_positive (k : ℝ) (hk : 0<k) :
 11398      0<k/(Real.pi*Real.cosh k^2) := by positivity
 11399  
 11400  theorem gibbs_scalar_matter_density_first_variation {J : Type} [Fintype J]
 11401      (g h : TensorField4) (w : J → CovectorField4) (k : J → ℝ)
 11402      (x : Coordinate4) (hg : IsUnit (g x)) (hh : (h x)ᵀ=h x) :
 11403      HasDerivAt (fun t : ℝ => scalarMatterDensity (g x+t • h x) (fun j => w j x)
 11404        (fun j => k j/(Real.pi*Real.cosh (k j)^2)))
 11405        (-metricVolumeDensity (g x)/2*(∑ a : Fin 4, ∑ b : Fin 4,
 11406          ((g x)⁻¹*(finiteCovectorStressField g (fun y => (g y)⁻¹) w (fun _ => 1)
 11407            (fun j => k j/(Real.pi*Real.cosh (k j)^2)) x)*(g x)⁻¹) a b*h x a b)) 0 := by
 11408    simpa only [scalar_stress_equals_finite_field] using
 11409      scalar_matter_density_covariant_variation (g x) (h x) (fun j => w j x)
 11410        (fun j => k j/(Real.pi*Real.cosh (k j)^2)) hg hh
 11411  
 11412  #print axioms determinantMultilinear
 11413  #print axioms determinant_row_first_variation
 11414  #print axioms determinant_row_replacement
 11415  #print axioms determinant_first_variation
 11416  #print axioms absolute_determinant_first_variation
 11417  #print axioms metric_volume_first_variation
 11418  #print axioms quadratic_inverse_first_variation
 11419  #print axioms scalarMatterDensity
 11420  #print axioms scalar_density_raw_first_variation
 11421  #print axioms scalarMatterStress
 11422  #print axioms scalar_matter_stress_formula
 11423  #print axioms quadratic_trace_outer
 11424  #print axioms stress_trace_variation
 11425  #print axioms scalar_matter_density_first_variation
 11426  #print axioms scalar_matter_density_raised_trace
 11427  #print axioms symmetric_trace_pairing
 11428  #print axioms scalar_matter_density_covariant_variation
 11429  #print axioms scalar_stress_equals_finite_field
 11430  #print axioms gibbs_scalar_coupling_positive
 11431  #print axioms gibbs_scalar_matter_density_first_variation
 11432  end
 11433  end ChatgptAudit.ScalarMatterVariation
 11434  ''',
 11435      "TGLExt/SigmaMatterConservation.lean":
 11436  r'''-- ---------------------------------------------------------------------
 11437  -- PEDRA DA BANCADA CHATGPT — LOTE 063..066 (09/09/2026, noite), transposta em 10/09/2026 (ENTREGA_067 = elo do lote)
 11438  -- Os 21 modulos restantes da bancada (elos 83 -> 93 -> 98 da cadeia de copias integradas; 77 ja na v338).
 11439  --   063 (6 modulos, 113 teoremas): RESPOSTA GIBBS ANTES DA FONTE — protocolo misto (W = X + Z, medicao Z, s = v^2 t^2):
 11440  --     igualdade das respostas de entropia e energia de referencia na ordem quadratica; a fonte calculada da resposta com
 11441  --     conservacao por closed/wave; o seletor transporta o registro; O LIMITE LOCAL DE INTERACOES EXTENSIVAS (Lean);
 11442  --     a lei fisica de area e a metrica seguem entradas. [DERIVED, escrito]: Araki/GNS, tempo global, KMS no fecho C*.
 11443  --   065 (10 modulos, 108 teoremas): estabilidade do prefixo do caracter, resolucao finita, controle de malha do
 11444  --     registro, cotas de erro da resposta finita, precisao finita de Gibbs misto, janela de amostragem; METRICA DE
 11445  --     FISHER-LORENTZ SELECIONADA, variacao da densidade de materia escalar, ponte Fisher-Gibbs, CONSERVACAO sigma.
 11446  --   066 (5 modulos, 67 teoremas): sigma DOS MESMOS P (phi_j = sqrt(P_j/(1 - P_s))), resposta de Gibbs ASSINADA (dois
 11447  --     sinais com probabilidades positivas), esperanca negativa renormalizada, cobertura, reconstrucao por DEZ LIMITES
 11448  --     (SignedGibbsFiniteRecord); T e entrada; nao se identifica o observavel com stress de QFT.
 11449  --   Estatuto: [REAL] o compilado; [INPUT] a lei de area, a metrica, T, a acao/particao; [DERIVED + KNOWN] Araki, GNS,
 11450  --   KMS C*; [OPEN] correspondencia geral de selecao/materia/protocolo/area, realizacao interagente, anomalias, UV.
 11451  --   As ENTREGAS 067..087 sao MATEMATICA ESCRITA REVISADA (CAS, sem Lean) — registradas no diario e no Atlas como
 11452  --   [DERIVED], nao como flags; a propria bancada: "nao promover demonstracoes escritas a flags de compilacao".
 11453  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (98 -> 93 -> 83 -> 77...),
 11454  --   77 ja no kernel pulados; 21/21 hashes lidos dos bytes; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 11455  --   21/21 contra o kernel v338, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 11456  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 11457  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 11458  -- ---------------------------------------------------------------------
 11459  import TGLExt.FiniteCoherentSources
 11460  import TGLExt.MixedGibbsGravitationalBridge
 11461  
 11462  set_option autoImplicit false
 11463  set_option maxHeartbeats 2500000
 11464  namespace ChatgptAudit.SigmaMatter
 11465  open Matrix Filter Topology Set TGLExt ChatgptAudit
 11466    ChatgptAudit.Coherent023 ChatgptAudit.FiniteCoherentSource
 11467    ChatgptAudit.GravitationalRecord ChatgptAudit.GeneralMetric
 11468    ChatgptAudit.GeneralClausius ChatgptAudit.AngularTensorCodec
 11469    ChatgptAudit.ProbeSource ChatgptAudit.MixedGibbsGravity
 11470    ChatgptAudit.Micro021
 11471  open scoped ContDiff
 11472  noncomputable section
 11473  variable {J : Type} [Fintype J]
 11474  
 11475  /-- The total divergence is the aggregate force; individual waves need not vanish. -/
 11476  theorem finite_closed_stress_divergence
 11477      (U : Set Coordinate4) (hU : IsOpen U)
 11478      (g gi : TensorField4) (Gamma : ConnectionField4) (w : J → CovectorField4)
 11479      (weight coupling : J → ℝ) (hg : SmoothMatrixOn U g) (hgi : SmoothMatrixOn U gi)
 11480      (hw : ∀ q, SmoothVectorOn U (w q))
 11481      (hm : MetricCompatibleOn U g Gamma) (hs : ∀ x∈U, (g x)ᵀ=g x)
 11482      (hl : ∀ x∈U, gi x*g x=1) (hr : ∀ x∈U, g x*gi x=1)
 11483      (ht : ∀ x∈U, ∀ i j k, Gamma x i k j=Gamma x j k i)
 11484      (hc : ∀ q, ClosedCovectorOn U (w q)) (x : Coordinate4) (hx : x∈U) (j : Fin 4) :
 11485      tensorFieldDivergence gi Gamma (finiteCovectorStressField g gi w weight coupling) x j =
 11486        ∑ q, weight q*coupling q*(covectorDivergence gi Gamma (w q) x*w q x j) := by
 11487    rw [finite_covector_stress_divergence U hU g gi Gamma w weight coupling hg hgi hw x hx j]
 11488    apply Finset.sum_congr rfl
 11489    intro q _
 11490    rw [covector_stress_divergence_closed g gi Gamma (w q) (coupling q) x
 11491      (smooth_matrix_differentiableAt U hU g hg x hx)
 11492      (smooth_matrix_differentiableAt U hU gi hgi x hx)
 11493      (smooth_vector_differentiableAt U hU (w q) (hw q) x hx)
 11494      (hl x hx) (inverse_symmetric_of_symmetric (g x) (gi x) (hs x hx) (hl x hx))
 11495      (hm x hx) (fun i => inverse_metric_derivative U hU g gi Gamma hg hgi hm hl hr x hx i)
 11496      (covector_derivative_symmetric Gamma (w q) x (hc q x hx) (ht x hx)) j]
 11497    ring
 11498  
 11499  theorem finite_stress_conserved_of_aggregate
 11500      (U : Set Coordinate4) (hU : IsOpen U)
 11501      (g gi : TensorField4) (Gamma : ConnectionField4) (w : J → CovectorField4)
 11502      (weight coupling : J → ℝ) (hg : SmoothMatrixOn U g) (hgi : SmoothMatrixOn U gi)
 11503      (hw : ∀ q, SmoothVectorOn U (w q))
 11504      (hm : MetricCompatibleOn U g Gamma) (hs : ∀ x∈U, (g x)ᵀ=g x)
 11505      (hl : ∀ x∈U, gi x*g x=1) (hr : ∀ x∈U, g x*gi x=1)
 11506      (ht : ∀ x∈U, ∀ i j k, Gamma x i k j=Gamma x j k i)
 11507      (hc : ∀ q, ClosedCovectorOn U (w q))
 11508      (hforce : ∀ x∈U, ∀ j, ∑ q,
 11509        weight q*coupling q*(covectorDivergence gi Gamma (w q) x*w q x j)=0) :
 11510      ∀ x∈U, ∀ j, tensorFieldDivergence gi Gamma
 11511        (finiteCovectorStressField g gi w weight coupling) x j=0 := by
 11512    intro x hx j
 11513    rw [finite_closed_stress_divergence U hU g gi Gamma w weight coupling hg hgi hw
 11514      hm hs hl hr ht hc x hx j]
 11515    exact hforce x hx j
 11516  
 11517  /-- A scalar potential is shared by its gradient and its wave equation. -/
 11518  def potentialFamily (phi : J → Coordinate4 → ℝ) : J → CovectorField4 :=
 11519    fun q => potentialCovector (phi q)
 11520  
 11521  omit [Fintype J] in
 11522  theorem potential_family_smooth (U : Set Coordinate4) (hU : IsOpen U)
 11523      (phi : J → Coordinate4 → ℝ) (hphi : ∀ q, ContDiffOn ℝ ∞ (phi q) U) (q : J) :
 11524      SmoothVectorOn U (potentialFamily phi q) :=
 11525    potential_covector_smooth U hU _ (hphi q)
 11526  
 11527  omit [Fintype J] in
 11528  theorem potential_family_closed (U : Set Coordinate4) (hU : IsOpen U)
 11529      (phi : J → Coordinate4 → ℝ) (hphi : ∀ q, ContDiffOn ℝ ∞ (phi q) U) (q : J) :
 11530      ClosedCovectorOn U (potentialFamily phi q) :=
 11531    potential_covector_closed U hU _ (hphi q)
 11532  
 11533  /-- Differentiating the sphere constraint derives its tangent identity on the open domain. -/
 11534  theorem sphere_constraint_tangent (U : Set Coordinate4) (hU : IsOpen U)
 11535      (phi : J → Coordinate4 → ℝ) (hphi : ∀ q, ContDiffOn ℝ ∞ (phi q) U)
 11536      (hnorm : ∀ x∈U, ∑ q, (phi q x)^2=1) (x : Coordinate4) (hx : x∈U) (j : Fin 4) :
 11537      ∑ q, phi q x*potentialFamily phi q x j=0 := by
 11538    have hd (q : J) : DifferentiableAt ℝ (phi q) x :=
 11539      ((hphi q).differentiableOn (by simp)).differentiableAt (hU.mem_nhds hx)
 11540    have he : (fun y => ∑ q, (phi q y)^2) =ᶠ[𝓝 x] (fun _ => (1:ℝ)) := by
 11541      filter_upwards [hU.mem_nhds hx] with y hy
 11542      exact hnorm y hy
 11543    have hz : fderiv ℝ (fun y => ∑ q, (phi q y)^2) x=0 := by
 11544      rw [he.fderiv_eq]
 11545      simp
 11546    have hsum : fderiv ℝ (fun y => ∑ q, (phi q y)^2) x=
 11547        ∑ q, (2*phi q x) • fderiv ℝ (phi q) x := by
 11548      calc fderiv ℝ (fun y => ∑ q, (phi q y)^2) x =
 11549          ∑ q, fderiv ℝ (fun y => (phi q y)^2) x :=
 11550            fderiv_fun_sum (fun q _ => (hd q).pow 2)
 11551        _ = _ := by
 11552          apply Finset.sum_congr rfl
 11553          intro q _
 11554          simpa using fderiv_fun_pow 2 (hd q)
 11555    rw [hsum] at hz
 11556    have hv := congrArg (fun L : Coordinate4 →L[ℝ] ℝ => L (Pi.single j 1)) hz
 11557    simp only [_root_.sum_apply,_root_.smul_apply,
 11558      _root_.zero_apply,smul_eq_mul] at hv
 11559    change (∑ q, (2*phi q x)*potentialFamily phi q x j)=0 at hv
 11560    have hh : 2*(∑ q, phi q x*potentialFamily phi q x j)=0 := by
 11561      rw [Finset.mul_sum]
 11562      convert! hv using 1
 11563      apply Finset.sum_congr rfl
 11564      intro q _
 11565      ring
 11566    linarith
 11567  
 11568  /-- A shared eigenvalue cancels after summing the constrained fields, even when nonzero. -/
 11569  theorem sigma_aggregate_cancellation (U : Set Coordinate4) (hU : IsOpen U)
 11570      (gi : TensorField4) (Gamma : ConnectionField4)
 11571      (phi : J → Coordinate4 → ℝ) (hphi : ∀ q, ContDiffOn ℝ ∞ (phi q) U)
 11572      (hnorm : ∀ x∈U, ∑ q, (phi q x)^2=1) (lambda : Coordinate4 → ℝ) (c : ℝ)
 11573      (heigen : ∀ q, ∀ x∈U,
 11574        covectorDivergence gi Gamma (potentialFamily phi q) x=lambda x*phi q x) :
 11575      ∀ x∈U, ∀ j, ∑ q,
 11576        c*(covectorDivergence gi Gamma (potentialFamily phi q) x*potentialFamily phi q x j)=0 := by
 11577    intro x hx j
 11578    calc (∑ q, c*(covectorDivergence gi Gamma (potentialFamily phi q) x*potentialFamily phi q x j)) =
 11579        c*lambda x*(∑ q, phi q x*potentialFamily phi q x j) := by
 11580          rw [Finset.mul_sum]
 11581          apply Finset.sum_congr rfl
 11582          intro q _
 11583          rw [heigen q x hx]
 11584          ring
 11585      _ = 0 := by rw [sphere_constraint_tangent U hU phi hphi hnorm x hx j,mul_zero]
 11586  
 11587  /-- Metric compatibility, inverse and torsion-free connection are derived from the metric. -/
 11588  theorem metric_finite_conserved_of_aggregate (U : Set Coordinate4) (hU : IsOpen U)
 11589      (g : TensorField4) (hg : SmoothMatrixOn U g) (hLor : ∀ x∈U, LorentzByCongruence (g x))
 11590      (w : J → CovectorField4) (weight coupling : J → ℝ)
 11591      (hw : ∀ q, SmoothVectorOn U (w q)) (hc : ∀ q, ClosedCovectorOn U (w q))
 11592      (hforce : ∀ x∈U, ∀ j, ∑ q, weight q*coupling q*
 11593        (covectorDivergence (metricInverse g) (leviCivitaField g (metricInverse g)) (w q) x*w q x j)=0) :
 11594      ∀ x∈U, ∀ j, tensorFieldDivergence (metricInverse g) (leviCivitaField g (metricInverse g))
 11595        (finiteCovectorStressField g (metricInverse g) w weight coupling) x j=0 := by
 11596    have hi := constructed_metric_inverse_smooth U g hg hLor
 11597    have hs : ∀ x∈U, (g x)ᵀ=g x := fun x hx => lorentz_metric_symmetric _ (hLor x hx)
 11598    have hl : ∀ x∈U, metricInverse g x*g x=1 := fun x hx => constructed_metric_inverse_left g x (hLor x hx)
 11599    have hr : ∀ x∈U, g x*metricInverse g x=1 := fun x hx => constructed_metric_inverse_right g x (hLor x hx)
 11600    exact finite_stress_conserved_of_aggregate U hU g (metricInverse g)
 11601      (leviCivitaField g (metricInverse g)) w weight coupling hg hi hw
 11602      (levi_civita_field_metric_compatible U hU g (metricInverse g) hs hl hr) hs hl hr
 11603      (levi_civita_field_torsion_free U hU g (metricInverse g) hs) hc hforce
 11604  
 11605  theorem metric_sigma_stress_conserved (U : Set Coordinate4) (hU : IsOpen U)
 11606      (g : TensorField4) (hg : SmoothMatrixOn U g) (hLor : ∀ x∈U, LorentzByCongruence (g x))
 11607      (phi : J → Coordinate4 → ℝ) (hphi : ∀ q, ContDiffOn ℝ ∞ (phi q) U)
 11608      (hnorm : ∀ x∈U, ∑ q, (phi q x)^2=1) (lambda : Coordinate4 → ℝ) (c : ℝ)
 11609      (heigen : ∀ q, ∀ x∈U, covectorDivergence (metricInverse g)
 11610        (leviCivitaField g (metricInverse g)) (potentialFamily phi q) x=lambda x*phi q x) :
 11611      ∀ x∈U, ∀ j, tensorFieldDivergence (metricInverse g) (leviCivitaField g (metricInverse g))
 11612        (finiteCovectorStressField g (metricInverse g) (potentialFamily phi) (fun _ => 1) (fun _ => c)) x j=0 := by
 11613    apply metric_finite_conserved_of_aggregate U hU g hg hLor (potentialFamily phi)
 11614      (fun _ => 1) (fun _ => c) (potential_family_smooth U hU phi hphi) (potential_family_closed U hU phi hphi)
 11615    simpa only [one_mul] using sigma_aggregate_cancellation U hU (metricInverse g)
 11616      (leviCivitaField g (metricInverse g)) phi hphi hnorm lambda c heigen
 11617  
 11618  def sigmaGibbsRecord {U : Set Coordinate4} (hU : IsOpen U) (metric : LorentzProbabilityRecord U)
 11619      (phi : J → Coordinate4 → ℝ) (hphi : ∀ q, ContDiffOn ℝ ∞ (phi q) U) (k : ℝ) :
 11620      GravitationalResponseRecord U :=
 11621    gibbsRecord metric (fun _ : J => k) (potentialFamily phi) (potential_family_smooth U hU phi hphi)
 11622  
 11623  theorem sigma_gibbs_metric {U : Set Coordinate4} (hU : IsOpen U) (metric : LorentzProbabilityRecord U)
 11624      (phi : J → Coordinate4 → ℝ) (hphi : ∀ q, ContDiffOn ℝ ∞ (phi q) U) (k : ℝ) :
 11625      recordMetric (sigmaGibbsRecord hU metric phi hphi k)=decodeRecord metric.data := rfl
 11626  
 11627  theorem sigma_gibbs_source {U : Set Coordinate4} (hU : IsOpen U) (metric : LorentzProbabilityRecord U)
 11628      (phi : J → Coordinate4 → ℝ) (hphi : ∀ q, ContDiffOn ℝ ∞ (phi q) U) (k : ℝ) (hk : 0<k) :
 11629      recordSource (sigmaGibbsRecord hU metric phi hphi k)=
 11630        finiteCovectorStressField (decodeRecord metric.data) (metricInverse (decodeRecord metric.data))
 11631          (potentialFamily phi) (fun _ => 1) (fun _ => k/(Real.pi*Real.cosh k^2)) :=
 11632    gibbs_record_source metric (fun _ => k) (fun _ => hk) (potentialFamily phi)
 11633      (potential_family_smooth U hU phi hphi)
 11634  
 11635  theorem sigma_gibbs_conserved {U : Set Coordinate4} (hU : IsOpen U) (metric : LorentzProbabilityRecord U)
 11636      (phi : J → Coordinate4 → ℝ) (hphi : ∀ q, ContDiffOn ℝ ∞ (phi q) U)
 11637      (hnorm : ∀ x∈U, ∑ q, (phi q x)^2=1) (lambda : Coordinate4 → ℝ) (k : ℝ) (hk : 0<k)
 11638      (heigen : ∀ q, ∀ x∈U, covectorDivergence (metricInverse (decodeRecord metric.data))
 11639        (leviCivitaField (decodeRecord metric.data) (metricInverse (decodeRecord metric.data)))
 11640        (potentialFamily phi q) x=lambda x*phi q x) :
 11641      ∀ x∈U, ∀ j, tensorFieldDivergence (metricInverse (decodeRecord metric.data))
 11642        (leviCivitaField (decodeRecord metric.data) (metricInverse (decodeRecord metric.data)))
 11643        (recordSource (sigmaGibbsRecord hU metric phi hphi k)) x j=0 := by
 11644    rw [sigma_gibbs_source hU metric phi hphi k hk]
 11645    exact metric_sigma_stress_conserved U hU _ (decoded_record_smooth metric.data) metric.lorentz
 11646      phi hphi hnorm lambda _ heigen
 11647  
 11648  /-- Area matching is retained; conservation is supplied by the aggregate sigma identity. -/
 11649  theorem sigma_gibbs_einstein_from_area {U : Set Coordinate4} (hU : IsOpen U) (hconn : IsPreconnected U)
 11650      (metric : LorentzProbabilityRecord U)
 11651      (phi : J → Coordinate4 → ℝ) (hphi : ∀ q, ContDiffOn ℝ ∞ (phi q) U)
 11652      (hnorm : ∀ x∈U, ∑ q, (phi q x)^2=1) (lambda : Coordinate4 → ℝ) (k : ℝ) (hk : 0<k)
 11653      (heigen : ∀ q, ∀ x∈U, covectorDivergence (metricInverse (decodeRecord metric.data))
 11654        (leviCivitaField (decodeRecord metric.data) (metricInverse (decodeRecord metric.data)))
 11655        (potentialFamily phi q) x=lambda x*phi q x)
 11656      (screens : MetricScreenFamily U (recordMetric (sigmaGibbsRecord hU metric phi hphi k)))
 11657      (eta : ℝ) (heta : eta≠0)
 11658      (harea : ∀ x (hx : x∈U) v (hv : v≠0)
 11659        (hn : tensorQuad (recordMetric (sigmaGibbsRecord hU metric phi hphi k) x) v=0),
 11660        Tendsto (fun t => (gibbsEntropyIncrement (fun _ : J => k) (fun q => potentialFamily phi q x) v t-eta*
 11661          (inducedArea (recordMetric (sigmaGibbsRecord hU metric phi hphi k)) (screens x hx v hv hn).curve
 11662            (screens x hx v hv hn).screen.vectors t-
 11663           inducedArea (recordMetric (sigmaGibbsRecord hU metric phi hphi k)) (screens x hx v hv hn).curve
 11664            (screens x hx v hv hn).screen.vectors 0))/t^2) (𝓝[<] (0:ℝ)) (𝓝 0)) :
 11665      ∃ cosmological : ℝ, ∀ x∈U,
 11666        geometricEinsteinTensor (recordMetric (sigmaGibbsRecord hU metric phi hphi k))
 11667          (metricInverse (recordMetric (sigmaGibbsRecord hU metric phi hphi k)))
 11668          (leviCivitaField (recordMetric (sigmaGibbsRecord hU metric phi hphi k))
 11669            (metricInverse (recordMetric (sigmaGibbsRecord hU metric phi hphi k)))) x +
 11670          cosmological • recordMetric (sigmaGibbsRecord hU metric phi hphi k) x =
 11671            (2*Real.pi/eta) • recordSource (sigmaGibbsRecord hU metric phi hphi k) x := by
 11672    apply record_einstein_from_area U hU hconn (sigmaGibbsRecord hU metric phi hphi k) screens eta heta
 11673    · exact sigma_gibbs_conserved hU metric phi hphi hnorm lambda k hk heigen
 11674    · intro x hx v hv hn
 11675      exact gibbs_area_transfers_to_record metric (fun _ : J => k) (fun _ => hk)
 11676        (potentialFamily phi) (potential_family_smooth U hU phi hphi) x v hx hn eta _ (harea x hx v hv hn)
 11677  
 11678  #print axioms finite_closed_stress_divergence
 11679  #print axioms finite_stress_conserved_of_aggregate
 11680  #print axioms potentialFamily
 11681  #print axioms potential_family_smooth
 11682  #print axioms potential_family_closed
 11683  #print axioms sphere_constraint_tangent
 11684  #print axioms sigma_aggregate_cancellation
 11685  #print axioms metric_finite_conserved_of_aggregate
 11686  #print axioms metric_sigma_stress_conserved
 11687  #print axioms sigmaGibbsRecord
 11688  #print axioms sigma_gibbs_metric
 11689  #print axioms sigma_gibbs_source
 11690  #print axioms sigma_gibbs_conserved
 11691  #print axioms sigma_gibbs_einstein_from_area
 11692  end
 11693  end ChatgptAudit.SigmaMatter
 11694  ''',
 11695      "TGLExt/FiniteCharacterResolution.lean":
 11696  r'''-- ---------------------------------------------------------------------
 11697  -- PEDRA DA BANCADA CHATGPT — LOTE 063..066 (09/09/2026, noite), transposta em 10/09/2026 (ENTREGA_067 = elo do lote)
 11698  -- Os 21 modulos restantes da bancada (elos 83 -> 93 -> 98 da cadeia de copias integradas; 77 ja na v338).
 11699  --   063 (6 modulos, 113 teoremas): RESPOSTA GIBBS ANTES DA FONTE — protocolo misto (W = X + Z, medicao Z, s = v^2 t^2):
 11700  --     igualdade das respostas de entropia e energia de referencia na ordem quadratica; a fonte calculada da resposta com
 11701  --     conservacao por closed/wave; o seletor transporta o registro; O LIMITE LOCAL DE INTERACOES EXTENSIVAS (Lean);
 11702  --     a lei fisica de area e a metrica seguem entradas. [DERIVED, escrito]: Araki/GNS, tempo global, KMS no fecho C*.
 11703  --   065 (10 modulos, 108 teoremas): estabilidade do prefixo do caracter, resolucao finita, controle de malha do
 11704  --     registro, cotas de erro da resposta finita, precisao finita de Gibbs misto, janela de amostragem; METRICA DE
 11705  --     FISHER-LORENTZ SELECIONADA, variacao da densidade de materia escalar, ponte Fisher-Gibbs, CONSERVACAO sigma.
 11706  --   066 (5 modulos, 67 teoremas): sigma DOS MESMOS P (phi_j = sqrt(P_j/(1 - P_s))), resposta de Gibbs ASSINADA (dois
 11707  --     sinais com probabilidades positivas), esperanca negativa renormalizada, cobertura, reconstrucao por DEZ LIMITES
 11708  --     (SignedGibbsFiniteRecord); T e entrada; nao se identifica o observavel com stress de QFT.
 11709  --   Estatuto: [REAL] o compilado; [INPUT] a lei de area, a metrica, T, a acao/particao; [DERIVED + KNOWN] Araki, GNS,
 11710  --   KMS C*; [OPEN] correspondencia geral de selecao/materia/protocolo/area, realizacao interagente, anomalias, UV.
 11711  --   As ENTREGAS 067..087 sao MATEMATICA ESCRITA REVISADA (CAS, sem Lean) — registradas no diario e no Atlas como
 11712  --   [DERIVED], nao como flags; a propria bancada: "nao promover demonstracoes escritas a flags de compilacao".
 11713  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (98 -> 93 -> 83 -> 77...),
 11714  --   77 ja no kernel pulados; 21/21 hashes lidos dos bytes; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 11715  --   21/21 contra o kernel v338, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 11716  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 11717  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 11718  -- ---------------------------------------------------------------------
 11719  import TGLExt.CharacterPrefixStability
 11720  
 11721  set_option autoImplicit false
 11722  set_option maxHeartbeats 800000
 11723  namespace ChatgptAudit.FiniteCharacterPrecision
 11724  open TGLExt ChatgptAudit.CocycleRealization ChatgptAudit.CharacterPrecision
 11725    ChatgptAudit.SelectedAtlas ChatgptAudit.GravitationalRecord
 11726  noncomputable section
 11727  
 11728  /-- A finite expression below the gap to the entire infinite tail. -/
 11729  def finiteSiteResolution (t : ℝ) (n : ℕ) : ℝ :=
 11730    geometricContrast t n - 2 * geometricContrast t (n + 1)
 11731  
 11732  /-- A finite minimum, using no infinite sum; the zero-prefix convention uses site zero. -/
 11733  def finitePrefixResolution (t : ℝ) : ℕ → ℝ
 11734    | 0 => finiteSiteResolution t 0
 11735    | N + 1 => min (finitePrefixResolution t N) (finiteSiteResolution t N)
 11736  
 11737  theorem finite_site_resolution_positive {t : ℝ} (ht : t ≠ 0) (n : ℕ) :
 11738      0 < finiteSiteResolution t n :=
 11739    sub_pos.mpr (geometric_contrast_strict_succ ht n)
 11740  
 11741  theorem finite_site_resolution_le_gap (t : ℝ) (n : ℕ) :
 11742      finiteSiteResolution t n ≤ siteGap t n := by
 11743    have h := geometric_contrast_tail_le t n
 11744    unfold finiteSiteResolution siteGap
 11745    linarith
 11746  
 11747  theorem finite_prefix_resolution_positive {t : ℝ} (ht : t ≠ 0) (N : ℕ) :
 11748      0 < finitePrefixResolution t N := by
 11749    induction N with
 11750    | zero => exact finite_site_resolution_positive ht 0
 11751    | succ N ih => exact lt_min ih (finite_site_resolution_positive ht N)
 11752  
 11753  theorem finite_prefix_resolution_le_gap (t : ℝ) (N : ℕ) :
 11754      finitePrefixResolution t N ≤ prefixGap t N := by
 11755    induction N with
 11756    | zero => exact finite_site_resolution_le_gap t 0
 11757    | succ N ih => exact min_le_min ih (finite_site_resolution_le_gap t N)
 11758  
 11759  theorem finite_threshold_resolves_prefix (t : ℝ) (u v : ℕ → Bool) (N : ℕ)
 11760      (hclose : |geometricLogReading t u - geometricLogReading t v| < finitePrefixResolution t N) :
 11761      SamePrefix u v N :=
 11762    near_readings_have_same_prefix t u v N
 11763      (lt_of_lt_of_le hclose (finite_prefix_resolution_le_gap t N))
 11764  
 11765  theorem finite_threshold_resolves_noisy_candidates (t z error : ℝ)
 11766      (u v : ℕ → Bool) (N : ℕ)
 11767      (hu : |geometricLogReading t u - z| ≤ error)
 11768      (hv : |geometricLogReading t v - z| ≤ error)
 11769      (hresolution : 2 * error < finitePrefixResolution t N) : SamePrefix u v N :=
 11770    noisy_candidates_have_same_prefix t z error u v N hu hv
 11771      (lt_of_lt_of_le hresolution (finite_prefix_resolution_le_gap t N))
 11772  
 11773  theorem finite_threshold_resolves_record_prefix {U : Set Coordinate4} [Nonempty U]
 11774      (t : ℝ) (R S : GravitationalResponseRecord U) (N : ℕ)
 11775      (hclose : |recordCharacter t R - recordCharacter t S| < finitePrefixResolution t N) :
 11776      SamePrefix (recordBits R) (recordBits S) N :=
 11777    finite_threshold_resolves_prefix t (recordBits R) (recordBits S) N hclose
 11778  
 11779  theorem finite_threshold_resolves_record_cut {U : Set Coordinate4} [Nonempty U]
 11780      (t : ℝ) (R S : GravitationalResponseRecord U) (N n : ℕ) (k : RecordComponent) (q : ℚ)
 11781      (hindex : Encodable.encode (n, k, q) < N)
 11782      (hclose : |recordCharacter t R - recordCharacter t S| < finitePrefixResolution t N) :
 11783      (recordValue R (TopologicalSpace.denseSeq U n) k < (q : ℝ) ↔
 11784        recordValue S (TopologicalSpace.denseSeq U n) k < (q : ℝ)) :=
 11785    near_record_characters_same_rational_cut t R S N n k q hindex
 11786      (lt_of_lt_of_le hclose (finite_prefix_resolution_le_gap t N))
 11787  
 11788  #print axioms finiteSiteResolution
 11789  #print axioms finitePrefixResolution
 11790  #print axioms finite_site_resolution_positive
 11791  #print axioms finite_site_resolution_le_gap
 11792  #print axioms finite_prefix_resolution_positive
 11793  #print axioms finite_prefix_resolution_le_gap
 11794  #print axioms finite_threshold_resolves_prefix
 11795  #print axioms finite_threshold_resolves_noisy_candidates
 11796  #print axioms finite_threshold_resolves_record_prefix
 11797  #print axioms finite_threshold_resolves_record_cut
 11798  end
 11799  end ChatgptAudit.FiniteCharacterPrecision
 11800  ''',
 11801      "TGLExt/RecordCharacterMeshControl.lean":
 11802  r'''-- ---------------------------------------------------------------------
 11803  -- PEDRA DA BANCADA CHATGPT — LOTE 063..066 (09/09/2026, noite), transposta em 10/09/2026 (ENTREGA_067 = elo do lote)
 11804  -- Os 21 modulos restantes da bancada (elos 83 -> 93 -> 98 da cadeia de copias integradas; 77 ja na v338).
 11805  --   063 (6 modulos, 113 teoremas): RESPOSTA GIBBS ANTES DA FONTE — protocolo misto (W = X + Z, medicao Z, s = v^2 t^2):
 11806  --     igualdade das respostas de entropia e energia de referencia na ordem quadratica; a fonte calculada da resposta com
 11807  --     conservacao por closed/wave; o seletor transporta o registro; O LIMITE LOCAL DE INTERACOES EXTENSIVAS (Lean);
 11808  --     a lei fisica de area e a metrica seguem entradas. [DERIVED, escrito]: Araki/GNS, tempo global, KMS no fecho C*.
 11809  --   065 (10 modulos, 108 teoremas): estabilidade do prefixo do caracter, resolucao finita, controle de malha do
 11810  --     registro, cotas de erro da resposta finita, precisao finita de Gibbs misto, janela de amostragem; METRICA DE
 11811  --     FISHER-LORENTZ SELECIONADA, variacao da densidade de materia escalar, ponte Fisher-Gibbs, CONSERVACAO sigma.
 11812  --   066 (5 modulos, 67 teoremas): sigma DOS MESMOS P (phi_j = sqrt(P_j/(1 - P_s))), resposta de Gibbs ASSINADA (dois
 11813  --     sinais com probabilidades positivas), esperanca negativa renormalizada, cobertura, reconstrucao por DEZ LIMITES
 11814  --     (SignedGibbsFiniteRecord); T e entrada; nao se identifica o observavel com stress de QFT.
 11815  --   Estatuto: [REAL] o compilado; [INPUT] a lei de area, a metrica, T, a acao/particao; [DERIVED + KNOWN] Araki, GNS,
 11816  --   KMS C*; [OPEN] correspondencia geral de selecao/materia/protocolo/area, realizacao interagente, anomalias, UV.
 11817  --   As ENTREGAS 067..087 sao MATEMATICA ESCRITA REVISADA (CAS, sem Lean) — registradas no diario e no Atlas como
 11818  --   [DERIVED], nao como flags; a propria bancada: "nao promover demonstracoes escritas a flags de compilacao".
 11819  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (98 -> 93 -> 83 -> 77...),
 11820  --   77 ja no kernel pulados; 21/21 hashes lidos dos bytes; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 11821  --   21/21 contra o kernel v338, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 11822  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 11823  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 11824  -- ---------------------------------------------------------------------
 11825  import TGLExt.CharacterPrefixStability
 11826  
 11827  set_option autoImplicit false
 11828  set_option maxHeartbeats 1000000
 11829  namespace ChatgptAudit.RecordMeshPrecision
 11830  open Filter Topology Set TGLExt ChatgptAudit.SelectedAtlas
 11831    ChatgptAudit.GravitationalRecord ChatgptAudit.CharacterPrecision
 11832  noncomputable section
 11833  variable {U : Set Coordinate4} [Nonempty U]
 11834  
 11835  /-- A resolved pair of rational cuts bounds the second record at an actual dense probe. -/
 11836  theorem close_character_preserves_probe_interval
 11837      (t : ℝ) (R S : GravitationalResponseRecord U) (N n : ℕ)
 11838      (k : RecordComponent) (lower upper : ℚ)
 11839      (hlowIndex : Encodable.encode (n, k, lower) < N)
 11840      (huppIndex : Encodable.encode (n, k, upper) < N)
 11841      (hclose : |recordCharacter t R - recordCharacter t S| < prefixGap t N)
 11842      (hlow : (lower : ℝ) ≤ recordValue R (TopologicalSpace.denseSeq U n) k)
 11843      (hupp : recordValue R (TopologicalSpace.denseSeq U n) k < (upper : ℝ)) :
 11844      (lower : ℝ) ≤ recordValue S (TopologicalSpace.denseSeq U n) k ∧
 11845        recordValue S (TopologicalSpace.denseSeq U n) k < (upper : ℝ) := by
 11846    have hlo := near_record_characters_same_rational_cut t R S N n k lower hlowIndex hclose
 11847    have hup := near_record_characters_same_rational_cut t R S N n k upper huppIndex hclose
 11848    constructor
 11849    · exact le_of_not_gt (fun hs => (not_lt_of_ge hlow) (hlo.mpr hs))
 11850    · exact hup.mp hupp
 11851  
 11852  theorem close_character_controls_probe_value
 11853      (t : ℝ) (R S : GravitationalResponseRecord U) (N n : ℕ)
 11854      (k : RecordComponent) (lower upper : ℚ) (error : ℝ)
 11855      (hlowIndex : Encodable.encode (n, k, lower) < N)
 11856      (huppIndex : Encodable.encode (n, k, upper) < N)
 11857      (hclose : |recordCharacter t R - recordCharacter t S| < prefixGap t N)
 11858      (hlow : (lower : ℝ) ≤ recordValue R (TopologicalSpace.denseSeq U n) k)
 11859      (hupp : recordValue R (TopologicalSpace.denseSeq U n) k < (upper : ℝ))
 11860      (hwidth : (upper : ℝ) - (lower : ℝ) ≤ error) :
 11861      |recordValue R (TopologicalSpace.denseSeq U n) k -
 11862        recordValue S (TopologicalSpace.denseSeq U n) k| ≤ error := by
 11863    obtain ⟨hslo, hsupp⟩ := close_character_preserves_probe_interval
 11864      t R S N n k lower upper hlowIndex huppIndex hclose hlow hupp
 11865    exact abs_le.mpr ⟨by linarith, by linarith⟩
 11866  
 11867  omit [Nonempty U] in
 11868  /-- Finite sample control propagates under a shared, explicit spatial Lipschitz bound. -/
 11869  theorem record_mesh_error_from_samples (R S : GravitationalResponseRecord U)
 11870      (K : Set U) (M : ℕ) (samples : Fin M → U) (L radius error : ℝ)
 11871      (hL : 0 ≤ L)
 11872      (hR : ∀ x y : U, ∀ k, |recordValue R x k - recordValue R y k| ≤ L * dist x y)
 11873      (hS : ∀ x y : U, ∀ k, |recordValue S x k - recordValue S y k| ≤ L * dist x y)
 11874      (hcover : ∀ x ∈ K, ∃ j : Fin M, dist x (samples j) ≤ radius)
 11875      (hsamples : ∀ j : Fin M, ∀ k,
 11876        |recordValue R (samples j) k - recordValue S (samples j) k| ≤ error) :
 11877      ∀ x ∈ K, ∀ k, |recordValue R x k - recordValue S x k| ≤ error + 2 * L * radius := by
 11878    intro x hx k
 11879    obtain ⟨j, hj⟩ := hcover x hx
 11880    have hbound := mul_le_mul_of_nonneg_left hj hL
 11881    have hr := (hR x (samples j) k).trans hbound
 11882    have hs := (hS x (samples j) k).trans hbound
 11883    have hc := hsamples j k
 11884    have htriangle1 := abs_sub_le (recordValue R x k) (recordValue R (samples j) k)
 11885      (recordValue S x k)
 11886    have htriangle2 := abs_sub_le (recordValue R (samples j) k)
 11887      (recordValue S (samples j) k) (recordValue S x k)
 11888    rw [abs_sub_comm (recordValue S (samples j) k)] at htriangle2
 11889    linarith
 11890  
 11891  /-- Actual character proximity yields a uniform finite-mesh error for record components.
 11892  It does not create a physical metric, the mesh, regularity, or a noisy decoder outside the image. -/
 11893  theorem near_characters_control_record_fields_on_mesh
 11894      (t : ℝ) (R S : GravitationalResponseRecord U) (N M : ℕ) (K : Set U)
 11895      (L radius error : ℝ) (lower upper : Fin M → RecordComponent → ℚ)
 11896      (hL : 0 ≤ L)
 11897      (hR : ∀ x y : U, ∀ k, |recordValue R x k - recordValue R y k| ≤ L * dist x y)
 11898      (hS : ∀ x y : U, ∀ k, |recordValue S x k - recordValue S y k| ≤ L * dist x y)
 11899      (hcover : ∀ x ∈ K, ∃ j : Fin M,
 11900        dist x (TopologicalSpace.denseSeq U j.val) ≤ radius)
 11901      (hlowIndex : ∀ j : Fin M, ∀ k, Encodable.encode (j.val, k, lower j k) < N)
 11902      (huppIndex : ∀ j : Fin M, ∀ k, Encodable.encode (j.val, k, upper j k) < N)
 11903      (hclose : |recordCharacter t R - recordCharacter t S| < prefixGap t N)
 11904      (hlow : ∀ j : Fin M, ∀ k,
 11905        (lower j k : ℝ) ≤ recordValue R (TopologicalSpace.denseSeq U j.val) k)
 11906      (hupp : ∀ j : Fin M, ∀ k,
 11907        recordValue R (TopologicalSpace.denseSeq U j.val) k < (upper j k : ℝ))
 11908      (hwidth : ∀ j : Fin M, ∀ k, (upper j k : ℝ) - (lower j k : ℝ) ≤ error) :
 11909      ∀ x ∈ K, ∀ k, |recordValue R x k - recordValue S x k| ≤ error + 2 * L * radius := by
 11910    apply record_mesh_error_from_samples R S K M
 11911      (fun j => TopologicalSpace.denseSeq U j.val) L radius error hL hR hS hcover
 11912    intro j k
 11913    exact close_character_controls_probe_value t R S N j.val k (lower j k) (upper j k)
 11914      error (hlowIndex j k) (huppIndex j k) hclose (hlow j k) (hupp j k) (hwidth j k)
 11915  
 11916  #print axioms close_character_preserves_probe_interval
 11917  #print axioms close_character_controls_probe_value
 11918  #print axioms record_mesh_error_from_samples
 11919  #print axioms near_characters_control_record_fields_on_mesh
 11920  end
 11921  end ChatgptAudit.RecordMeshPrecision
 11922  ''',
 11923      "TGLExt/MixedGibbsFiniteAccuracy.lean":
 11924  r'''-- ---------------------------------------------------------------------
 11925  -- PEDRA DA BANCADA CHATGPT — LOTE 063..066 (09/09/2026, noite), transposta em 10/09/2026 (ENTREGA_067 = elo do lote)
 11926  -- Os 21 modulos restantes da bancada (elos 83 -> 93 -> 98 da cadeia de copias integradas; 77 ja na v338).
 11927  --   063 (6 modulos, 113 teoremas): RESPOSTA GIBBS ANTES DA FONTE — protocolo misto (W = X + Z, medicao Z, s = v^2 t^2):
 11928  --     igualdade das respostas de entropia e energia de referencia na ordem quadratica; a fonte calculada da resposta com
 11929  --     conservacao por closed/wave; o seletor transporta o registro; O LIMITE LOCAL DE INTERACOES EXTENSIVAS (Lean);
 11930  --     a lei fisica de area e a metrica seguem entradas. [DERIVED, escrito]: Araki/GNS, tempo global, KMS no fecho C*.
 11931  --   065 (10 modulos, 108 teoremas): estabilidade do prefixo do caracter, resolucao finita, controle de malha do
 11932  --     registro, cotas de erro da resposta finita, precisao finita de Gibbs misto, janela de amostragem; METRICA DE
 11933  --     FISHER-LORENTZ SELECIONADA, variacao da densidade de materia escalar, ponte Fisher-Gibbs, CONSERVACAO sigma.
 11934  --   066 (5 modulos, 67 teoremas): sigma DOS MESMOS P (phi_j = sqrt(P_j/(1 - P_s))), resposta de Gibbs ASSINADA (dois
 11935  --     sinais com probabilidades positivas), esperanca negativa renormalizada, cobertura, reconstrucao por DEZ LIMITES
 11936  --     (SignedGibbsFiniteRecord); T e entrada; nao se identifica o observavel com stress de QFT.
 11937  --   Estatuto: [REAL] o compilado; [INPUT] a lei de area, a metrica, T, a acao/particao; [DERIVED + KNOWN] Araki, GNS,
 11938  --   KMS C*; [OPEN] correspondencia geral de selecao/materia/protocolo/area, realizacao interagente, anomalias, UV.
 11939  --   As ENTREGAS 067..087 sao MATEMATICA ESCRITA REVISADA (CAS, sem Lean) — registradas no diario e no Atlas como
 11940  --   [DERIVED], nao como flags; a propria bancada: "nao promover demonstracoes escritas a flags de compilacao".
 11941  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (98 -> 93 -> 83 -> 77...),
 11942  --   77 ja no kernel pulados; 21/21 hashes lidos dos bytes; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 11943  --   21/21 contra o kernel v338, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 11944  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 11945  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 11946  -- ---------------------------------------------------------------------
 11947  import TGLExt.FiniteResponseErrorBounds
 11948  import Mathlib.Analysis.Calculus.Taylor
 11949  
 11950  set_option autoImplicit false
 11951  set_option maxHeartbeats 1800000
 11952  namespace ChatgptAudit.GibbsAccuracy
 11953  open Set Matrix TGLExt ChatgptAudit ChatgptAudit.MixedQuadraticGibbs
 11954    ChatgptAudit.MixedGibbsGravity ChatgptAudit.ProbeSource
 11955    ChatgptAudit.Coherent023 ChatgptAudit.FiniteResponseRecord
 11956    ChatgptAudit.FullSourceResponse ChatgptAudit.ResponseError
 11957  open scoped ContDiff
 11958  noncomputable section
 11959  variable {J : Type} [Fintype J]
 11960  
 11961  theorem mixed_entropy_smooth {k : ℝ} (hk : 0 < k) :
 11962      ContDiff ℝ ∞ (fun s => finiteEntropy (mixedWeights k s)) := by
 11963    unfold finiteEntropy entropyAtom
 11964    apply ContDiff.sum
 11965    intro i _
 11966    exact ((mixed_weights_smooth hk i).mul
 11967      ((mixed_weights_smooth hk i).log (fun s => ne_of_gt (mixed_weights_interior hk s i).1))).neg
 11968  
 11969  theorem first_order_taylor_interval_bound (f : ℝ → ℝ) (a : ℝ)
 11970      (hf : ContDiff ℝ ∞ f) (hderiv : HasDerivAt f a 0) :
 11971      ∃ C : ℝ, 0 ≤ C ∧ ∀ s ∈ Icc (0 : ℝ) 1, |f s-f 0-a*s| ≤ C*s^2 := by
 11972    have hd : derivWithin f (Icc (0 : ℝ) 1) 0 = a :=
 11973      hderiv.hasDerivWithinAt.derivWithin
 11974        ((uniqueDiffOn_Icc (show (0 : ℝ)<1 by norm_num)) 0 (by simp))
 11975    have ht (s : ℝ) : taylorWithinEval f 1 (Icc (0 : ℝ) 1) 0 s = f 0 + s*a := by
 11976      rw [show (1 : ℕ)=0+1 from rfl,taylorWithinEval_succ]
 11977      simp [iteratedDerivWithin_one,hd]
 11978    obtain ⟨C,hC⟩ := exists_taylor_mean_remainder_bound (n:=1)
 11979      (show (0 : ℝ)≤1 by norm_num) (hf.of_le (ENat.natCast_le_of_coe_top_le_withTop le_rfl 2)).contDiffOn
 11980    refine ⟨max C 0,le_max_right _ _,fun s hs => ?_⟩
 11981    have h := hC s hs
 11982    rw [ht,Real.norm_eq_abs] at h
 11983    calc
 11984      |f s-f 0-a*s| = |f s-(f 0+s*a)| := by congr 1; ring
 11985      _ ≤ C*s^2 := by simpa using h
 11986      _ ≤ max C 0*s^2 := mul_le_mul_of_nonneg_right (le_max_left _ _) (sq_nonneg s)
 11987  
 11988  theorem mixed_entropy_parameter_remainder {k : ℝ} (hk : 0 < k) :
 11989      ∃ C : ℝ, 0 ≤ C ∧ ∀ s ∈ Icc (0 : ℝ) 1,
 11990        |finiteEntropy (mixedWeights k s)-finiteEntropy (mixedBase k)-
 11991          (-k/Real.cosh k^2)*s| ≤ C*s^2 := by
 11992    have h := first_order_taylor_interval_bound _ _ (mixed_entropy_smooth hk)
 11993      (mixed_entropy_first_jet hk)
 11994    have hz : mixedWeights k 0=mixedBase k := funext (mixed_weights_zero hk)
 11995    simpa only [hz] using h
 11996  
 11997  theorem quadratic_entropy_remainder {k : ℝ} (hk : 0 < k) (velocity : ℝ) :
 11998      ∃ C : ℝ, 0 ≤ C ∧ ∀ t : ℝ, velocity^2*t^2 ≤ 1 →
 11999        |finiteEntropy (quadraticWeights k velocity t)-finiteEntropy (mixedBase k)-
 12000          (-k/Real.cosh k^2*velocity^2)*t^2| ≤ C*t^4 := by
 12001    obtain ⟨C,hC,h⟩ := mixed_entropy_parameter_remainder hk
 12002    refine ⟨C*velocity^4,by positivity,fun t ht => ?_⟩
 12003    have hs := h (velocity^2*t^2) ⟨by positivity,ht⟩
 12004    simpa only [quadraticWeights,mul_pow,←pow_mul,mul_assoc] using hs
 12005  
 12006  theorem finite_gibbs_entropy_remainder (k : J → ℝ) (hk : ∀ j, 0 < k j)
 12007      (w : J → Coordinate4) (d : Coordinate4) :
 12008      ∃ C : ℝ, 0 ≤ C ∧ ∀ t : ℝ, (∀ j, (covectorRead (w j) d)^2*t^2 ≤ 1) →
 12009        |gibbsEntropyIncrement k w d t-
 12010          probeEntropyResponse (fun j => gibbsSlope (k j)) w d*t^2| ≤ C*t^4 := by
 12011    choose C hC h using fun j => quadratic_entropy_remainder (hk j) (covectorRead (w j) d)
 12012    refine ⟨∑ j,C j,Finset.sum_nonneg (fun j _ => hC j),fun t ht => ?_⟩
 12013    simp only [gibbsEntropyIncrement,probeEntropyResponse,
 12014      gibbs_response_coefficient _ _ (hk _),Finset.sum_mul,←Finset.sum_sub_distrib]
 12015    exact (Finset.abs_sum_le_sum_abs _ _).trans
 12016      (Finset.sum_le_sum (fun j _ => h j t (ht j)))
 12017  
 12018  def ProbeClockWindow (w : J → Coordinate4) (t : ℝ) : Prop :=
 12019    ∀ i : Fin 10, ∀ j, (covectorRead (w j) (probeDirections i))^2*t^2 ≤ 1
 12020  
 12021  theorem ten_probe_gibbs_remainder (k : J → ℝ) (hk : ∀ j, 0 < k j)
 12022      (w : J → Coordinate4) :
 12023      ∃ C : ℝ, 0 ≤ C ∧ ∀ t : ℝ, ProbeClockWindow w t → ∀ i : Fin 10,
 12024        |gibbsEntropyIncrement k w (probeDirections i) t-
 12025          sampleResponse (probeEntropyResponse (fun j => gibbsSlope (k j)) w) i*t^2| ≤ C*t^4 := by
 12026    choose C hC h using fun i : Fin 10 => finite_gibbs_entropy_remainder k hk w (probeDirections i)
 12027    refine ⟨∑ i,C i,Finset.sum_nonneg (fun i _ => hC i),fun t ht i => ?_⟩
 12028    exact (h i t (ht i)).trans (mul_le_mul_of_nonneg_right
 12029      (Finset.single_le_sum (fun j _ => hC j) (Finset.mem_univ i)) (by positivity))
 12030  
 12031  /-- The quartic truncation error is derived for the actual Gibbs protocol; noise is an input bound. -/
 12032  theorem gibbs_measured_source_error (k : J → ℝ) (hk : ∀ j, 0 < k j)
 12033      (w : J → Coordinate4) (g gi : Tensor4) {B G : ℝ} (hB : 0≤B)
 12034      (hg : ∀ i j, |g i j|≤G) (hgi : ∀ i j, |gi i j|≤B) :
 12035      ∃ C : ℝ, 0≤C ∧ ∀ (t noise : ℝ) (observed : ResponseSamples),
 12036        t≠0 → 0≤noise → ProbeClockWindow w t →
 12037        (∀ i, |observed i-gibbsEntropyIncrement k w (probeDirections i) t|≤noise) →
 12038        TensorErrorBound ((1+8*G*B)*(3*(noise/t^2+C*t^2)/(2*Real.pi)))
 12039          (decodeSource g gi (fun i => observed i/t^2))
 12040          (decodeSource g gi (sampleResponse (probeEntropyResponse (fun j => gibbsSlope (k j)) w))) := by
 12041    obtain ⟨C,hC,h⟩ := ten_probe_gibbs_remainder k hk w
 12042    refine ⟨C,hC,fun t noise observed ht hn hw hobs => ?_⟩
 12043    exact measured_source_error ht hn hC hB g gi hg hgi observed
 12044      (fun i => gibbsEntropyIncrement k w (probeDirections i) t) _ hobs (h t hw)
 12045  
 12046  #print axioms mixed_entropy_smooth
 12047  #print axioms first_order_taylor_interval_bound
 12048  #print axioms mixed_entropy_parameter_remainder
 12049  #print axioms quadratic_entropy_remainder
 12050  #print axioms finite_gibbs_entropy_remainder
 12051  #print axioms ProbeClockWindow
 12052  #print axioms ten_probe_gibbs_remainder
 12053  #print axioms gibbs_measured_source_error
 12054  end
 12055  end ChatgptAudit.GibbsAccuracy
 12056  ''',
 12057      "TGLExt/SelectedFisherGibbsBridge.lean":
 12058  r'''-- ---------------------------------------------------------------------
 12059  -- PEDRA DA BANCADA CHATGPT — LOTE 063..066 (09/09/2026, noite), transposta em 10/09/2026 (ENTREGA_067 = elo do lote)
 12060  -- Os 21 modulos restantes da bancada (elos 83 -> 93 -> 98 da cadeia de copias integradas; 77 ja na v338).
 12061  --   063 (6 modulos, 113 teoremas): RESPOSTA GIBBS ANTES DA FONTE — protocolo misto (W = X + Z, medicao Z, s = v^2 t^2):
 12062  --     igualdade das respostas de entropia e energia de referencia na ordem quadratica; a fonte calculada da resposta com
 12063  --     conservacao por closed/wave; o seletor transporta o registro; O LIMITE LOCAL DE INTERACOES EXTENSIVAS (Lean);
 12064  --     a lei fisica de area e a metrica seguem entradas. [DERIVED, escrito]: Araki/GNS, tempo global, KMS no fecho C*.
 12065  --   065 (10 modulos, 108 teoremas): estabilidade do prefixo do caracter, resolucao finita, controle de malha do
 12066  --     registro, cotas de erro da resposta finita, precisao finita de Gibbs misto, janela de amostragem; METRICA DE
 12067  --     FISHER-LORENTZ SELECIONADA, variacao da densidade de materia escalar, ponte Fisher-Gibbs, CONSERVACAO sigma.
 12068  --   066 (5 modulos, 67 teoremas): sigma DOS MESMOS P (phi_j = sqrt(P_j/(1 - P_s))), resposta de Gibbs ASSINADA (dois
 12069  --     sinais com probabilidades positivas), esperanca negativa renormalizada, cobertura, reconstrucao por DEZ LIMITES
 12070  --     (SignedGibbsFiniteRecord); T e entrada; nao se identifica o observavel com stress de QFT.
 12071  --   Estatuto: [REAL] o compilado; [INPUT] a lei de area, a metrica, T, a acao/particao; [DERIVED + KNOWN] Araki, GNS,
 12072  --   KMS C*; [OPEN] correspondencia geral de selecao/materia/protocolo/area, realizacao interagente, anomalias, UV.
 12073  --   As ENTREGAS 067..087 sao MATEMATICA ESCRITA REVISADA (CAS, sem Lean) — registradas no diario e no Atlas como
 12074  --   [DERIVED], nao como flags; a propria bancada: "nao promover demonstracoes escritas a flags de compilacao".
 12075  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (98 -> 93 -> 83 -> 77...),
 12076  --   77 ja no kernel pulados; 21/21 hashes lidos dos bytes; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 12077  --   21/21 contra o kernel v338, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 12078  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 12079  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 12080  -- ---------------------------------------------------------------------
 12081  import TGLExt.SelectedFisherLorentzMetric
 12082  import TGLExt.MixedGibbsGravitationalBridge
 12083  
 12084  set_option autoImplicit false
 12085  set_option maxHeartbeats 2000000
 12086  namespace ChatgptAudit.SelectedFisherGibbs
 12087  open Matrix Filter Topology Set TGLExt ChatgptAudit
 12088    ChatgptAudit.Coherent023 ChatgptAudit.FiniteCoherentSource
 12089    ChatgptAudit.GravitationalRecord ChatgptAudit.GeneralMetric
 12090    ChatgptAudit.GeneralClausius ChatgptAudit.AngularTensorCodec
 12091    ChatgptAudit.ProbeSource ChatgptAudit.MixedGibbsGravity
 12092    ChatgptAudit.Micro021 ChatgptAudit.SelectorRecord ChatgptAudit.SelectedAtlas
 12093    ChatgptAudit.SelectedFisher ChatgptAudit.FisherField
 12094  open scoped ContDiff
 12095  noncomputable section
 12096  variable {ι : Type} [Fintype ι] {U : Set Coordinate4}
 12097  
 12098  /-- The source covectors are derivatives of the same input probability observations. -/
 12099  def probabilityCovectors (P : SelectedProbabilityData ι U) : ι → CovectorField4 :=
 12100    fun i => potentialCovector (fun x => P.probabilities x i)
 12101  
 12102  theorem probability_covectors_smooth (P : SelectedProbabilityData ι U) (hU : IsOpen U)
 12103      (i : ι) : SmoothVectorOn U (probabilityCovectors P i) :=
 12104    potential_covector_smooth U hU _ (P.smooth i)
 12105  
 12106  theorem probability_covectors_closed (P : SelectedProbabilityData ι U) (hU : IsOpen U)
 12107      (i : ι) : ClosedCovectorOn U (probabilityCovectors P i) :=
 12108    potential_covector_closed U hU _ (P.smooth i)
 12109  
 12110  /-- Both metric and source probes are constructed from P before any balance law is imposed. -/
 12111  def selectedGibbsRecord (P : SelectedProbabilityData ι U) (hU : IsOpen U) (k : ι → ℝ) :
 12112      GravitationalResponseRecord U :=
 12113    gibbsRecord (selectedLorentzRecord P hU) k (probabilityCovectors P)
 12114      (probability_covectors_smooth P hU)
 12115  
 12116  theorem selected_gibbs_metric (P : SelectedProbabilityData ι U) (hU : IsOpen U) (k : ι → ℝ) :
 12117      recordMetric (selectedGibbsRecord P hU k)=selectedMetric P :=
 12118    selected_record_decodes_derived_metric P hU
 12119  
 12120  theorem selected_gibbs_source (P : SelectedProbabilityData ι U) (hU : IsOpen U)
 12121      (k : ι → ℝ) (hk : ∀ i, 0<k i) :
 12122      recordSource (selectedGibbsRecord P hU k)=
 12123        finiteCovectorStressField (selectedMetric P) (metricInverse (selectedMetric P))
 12124          (probabilityCovectors P) (fun _ => 1) (fun i => k i/(Real.pi*Real.cosh (k i)^2)) := by
 12125    have h := gibbs_record_source (selectedLorentzRecord P hU) k hk
 12126      (probabilityCovectors P) (probability_covectors_smooth P hU)
 12127    simpa only [selectedGibbsRecord,selected_record_decodes_derived_metric] using h
 12128  
 12129  theorem selected_gibbs_entropy_null_limit (P : SelectedProbabilityData ι U) (hU : IsOpen U)
 12130      (k : ι → ℝ) (hk : ∀ i, 0<k i) (x v : Coordinate4)
 12131      (hn : tensorQuad (selectedMetric P x) v=0) :
 12132      Tendsto (fun t => gibbsEntropyIncrement k (fun i => probabilityCovectors P i x) v t/t^2)
 12133        (𝓝[<] (0:ℝ)) (𝓝 (-Real.pi*tensorQuad (recordSource (selectedGibbsRecord P hU k) x) v)) := by
 12134    apply gibbs_entropy_null_limit (selectedLorentzRecord P hU) k hk
 12135      (probabilityCovectors P) (probability_covectors_smooth P hU) x v
 12136    simpa only [gibbs_record_metric,selected_record_decodes_derived_metric] using hn
 12137  
 12138  theorem selected_gibbs_modular_null_limit (P : SelectedProbabilityData ι U) (hU : IsOpen U)
 12139      (k : ι → ℝ) (hk : ∀ i, 0<k i) (x v : Coordinate4)
 12140      (hn : tensorQuad (selectedMetric P x) v=0) :
 12141      Tendsto (fun t => gibbsModularIncrement k (fun i => probabilityCovectors P i x) v t/t^2)
 12142        (𝓝[<] (0:ℝ)) (𝓝 (-Real.pi*tensorQuad (recordSource (selectedGibbsRecord P hU k) x) v)) := by
 12143    apply gibbs_modular_null_limit (selectedLorentzRecord P hU) k hk
 12144      (probabilityCovectors P) (probability_covectors_smooth P hU) x v
 12145    simpa only [gibbs_record_metric,selected_record_decodes_derived_metric] using hn
 12146  
 12147  /-- Smooth gradients are closed automatically; their wave equations are additional conditions. -/
 12148  theorem selected_gibbs_source_conserved (P : SelectedProbabilityData ι U) (hU : IsOpen U)
 12149      (k : ι → ℝ)
 12150      (hwave : ∀ i, CovectorWaveOn U (metricInverse (selectedMetric P))
 12151        (leviCivitaField (selectedMetric P) (metricInverse (selectedMetric P))) (probabilityCovectors P i)) :
 12152      ∀ x∈U, ∀ j, tensorFieldDivergence (metricInverse (recordMetric (selectedGibbsRecord P hU k)))
 12153        (leviCivitaField (recordMetric (selectedGibbsRecord P hU k))
 12154          (metricInverse (recordMetric (selectedGibbsRecord P hU k))))
 12155        (recordSource (selectedGibbsRecord P hU k)) x j=0 := by
 12156    apply probe_record_conserved hU (selectedLorentzRecord P hU) (fun i => gibbsSlope (k i))
 12157      (probabilityCovectors P) (probability_covectors_smooth P hU) (probability_covectors_closed P hU)
 12158    simpa only [selected_record_decodes_derived_metric] using hwave
 12159  
 12160  /-- Conditional Einstein equation for data P. This is not variation of an action in P. -/
 12161  theorem selected_gibbs_einstein_from_wave_area
 12162      (P : SelectedProbabilityData ι U) (hU : IsOpen U) (hconn : IsPreconnected U)
 12163      (k : ι → ℝ) (hk : ∀ i, 0<k i)
 12164      (hwave : ∀ i, CovectorWaveOn U (metricInverse (selectedMetric P))
 12165        (leviCivitaField (selectedMetric P) (metricInverse (selectedMetric P))) (probabilityCovectors P i))
 12166      (screens : MetricScreenFamily U (recordMetric (selectedGibbsRecord P hU k)))
 12167      (eta : ℝ) (heta : eta≠0)
 12168      (harea : ∀ x (hx : x∈U) v (hv : v≠0)
 12169        (hn : tensorQuad (recordMetric (selectedGibbsRecord P hU k) x) v=0),
 12170        Tendsto (fun t => (gibbsEntropyIncrement k (fun i => probabilityCovectors P i x) v t-eta*
 12171          (inducedArea (recordMetric (selectedGibbsRecord P hU k)) (screens x hx v hv hn).curve
 12172            (screens x hx v hv hn).screen.vectors t-
 12173           inducedArea (recordMetric (selectedGibbsRecord P hU k)) (screens x hx v hv hn).curve
 12174            (screens x hx v hv hn).screen.vectors 0))/t^2) (𝓝[<] (0:ℝ)) (𝓝 0)) :
 12175      ∃ cosmological : ℝ, ∀ x∈U,
 12176        geometricEinsteinTensor (recordMetric (selectedGibbsRecord P hU k))
 12177          (metricInverse (recordMetric (selectedGibbsRecord P hU k)))
 12178          (leviCivitaField (recordMetric (selectedGibbsRecord P hU k))
 12179            (metricInverse (recordMetric (selectedGibbsRecord P hU k)))) x +
 12180          cosmological • recordMetric (selectedGibbsRecord P hU k) x =
 12181            (2*Real.pi/eta) • recordSource (selectedGibbsRecord P hU k) x := by
 12182    apply gibbs_einstein_from_observed_area hU hconn (selectedLorentzRecord P hU) k hk
 12183      (probabilityCovectors P) (probability_covectors_smooth P hU) (probability_covectors_closed P hU)
 12184      ?_ screens eta heta harea
 12185    simpa only [selected_record_decodes_derived_metric] using hwave
 12186  
 12187  #print axioms probabilityCovectors
 12188  #print axioms probability_covectors_smooth
 12189  #print axioms probability_covectors_closed
 12190  #print axioms selectedGibbsRecord
 12191  #print axioms selected_gibbs_metric
 12192  #print axioms selected_gibbs_source
 12193  #print axioms selected_gibbs_entropy_null_limit
 12194  #print axioms selected_gibbs_modular_null_limit
 12195  #print axioms selected_gibbs_source_conserved
 12196  #print axioms selected_gibbs_einstein_from_wave_area
 12197  end
 12198  end ChatgptAudit.SelectedFisherGibbs
 12199  ''',
 12200      "TGLExt/GibbsSamplingWindow.lean":
 12201  r'''-- ---------------------------------------------------------------------
 12202  -- PEDRA DA BANCADA CHATGPT — LOTE 063..066 (09/09/2026, noite), transposta em 10/09/2026 (ENTREGA_067 = elo do lote)
 12203  -- Os 21 modulos restantes da bancada (elos 83 -> 93 -> 98 da cadeia de copias integradas; 77 ja na v338).
 12204  --   063 (6 modulos, 113 teoremas): RESPOSTA GIBBS ANTES DA FONTE — protocolo misto (W = X + Z, medicao Z, s = v^2 t^2):
 12205  --     igualdade das respostas de entropia e energia de referencia na ordem quadratica; a fonte calculada da resposta com
 12206  --     conservacao por closed/wave; o seletor transporta o registro; O LIMITE LOCAL DE INTERACOES EXTENSIVAS (Lean);
 12207  --     a lei fisica de area e a metrica seguem entradas. [DERIVED, escrito]: Araki/GNS, tempo global, KMS no fecho C*.
 12208  --   065 (10 modulos, 108 teoremas): estabilidade do prefixo do caracter, resolucao finita, controle de malha do
 12209  --     registro, cotas de erro da resposta finita, precisao finita de Gibbs misto, janela de amostragem; METRICA DE
 12210  --     FISHER-LORENTZ SELECIONADA, variacao da densidade de materia escalar, ponte Fisher-Gibbs, CONSERVACAO sigma.
 12211  --   066 (5 modulos, 67 teoremas): sigma DOS MESMOS P (phi_j = sqrt(P_j/(1 - P_s))), resposta de Gibbs ASSINADA (dois
 12212  --     sinais com probabilidades positivas), esperanca negativa renormalizada, cobertura, reconstrucao por DEZ LIMITES
 12213  --     (SignedGibbsFiniteRecord); T e entrada; nao se identifica o observavel com stress de QFT.
 12214  --   Estatuto: [REAL] o compilado; [INPUT] a lei de area, a metrica, T, a acao/particao; [DERIVED + KNOWN] Araki, GNS,
 12215  --   KMS C*; [OPEN] correspondencia geral de selecao/materia/protocolo/area, realizacao interagente, anomalias, UV.
 12216  --   As ENTREGAS 067..087 sao MATEMATICA ESCRITA REVISADA (CAS, sem Lean) — registradas no diario e no Atlas como
 12217  --   [DERIVED], nao como flags; a propria bancada: "nao promover demonstracoes escritas a flags de compilacao".
 12218  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (98 -> 93 -> 83 -> 77...),
 12219  --   77 ja no kernel pulados; 21/21 hashes lidos dos bytes; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 12220  --   21/21 contra o kernel v338, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 12221  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 12222  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 12223  -- ---------------------------------------------------------------------
 12224  import TGLExt.MixedGibbsFiniteAccuracy
 12225  
 12226  set_option autoImplicit false
 12227  set_option maxHeartbeats 1800000
 12228  namespace ChatgptAudit.GibbsWindow
 12229  open Matrix TGLExt ChatgptAudit ChatgptAudit.GibbsAccuracy
 12230    ChatgptAudit.MixedGibbsGravity ChatgptAudit.ProbeSource ChatgptAudit.Coherent023
 12231    ChatgptAudit.FiniteResponseRecord ChatgptAudit.FullSourceResponse ChatgptAudit.ResponseError
 12232  noncomputable section
 12233  variable {J : Type} [Fintype J]
 12234  
 12235  def probeSpeedBudget (w : J → Coordinate4) : ℝ :=
 12236    1 + ∑ i : Fin 10, ∑ j, |covectorRead (w j) (probeDirections i)|
 12237  
 12238  def probeTimeRadius (w : J → Coordinate4) : ℝ := 1 / probeSpeedBudget w
 12239  
 12240  theorem probe_speed_budget_positive (w : J → Coordinate4) : 0 < probeSpeedBudget w := by
 12241    unfold probeSpeedBudget
 12242    positivity
 12243  
 12244  theorem probe_time_radius_positive (w : J → Coordinate4) : 0 < probeTimeRadius w :=
 12245    one_div_pos.mpr (probe_speed_budget_positive w)
 12246  
 12247  theorem probe_speed_le_budget (w : J → Coordinate4) (i : Fin 10) (j : J) :
 12248      |covectorRead (w j) (probeDirections i)| ≤ probeSpeedBudget w := by
 12249    have hj : |covectorRead (w j) (probeDirections i)| ≤
 12250        ∑ j, |covectorRead (w j) (probeDirections i)| :=
 12251      Finset.single_le_sum (f := fun l : J => |covectorRead (w l) (probeDirections i)|)
 12252        (fun _ _ => abs_nonneg _) (Finset.mem_univ j)
 12253    have hi : (∑ j, |covectorRead (w j) (probeDirections i)|) ≤
 12254        ∑ i : Fin 10, ∑ j, |covectorRead (w j) (probeDirections i)| :=
 12255      Finset.single_le_sum (f := fun l : Fin 10 => ∑ j : J, |covectorRead (w j) (probeDirections l)|)
 12256        (fun _ _ => Finset.sum_nonneg (fun _ _ => abs_nonneg _))
 12257        (Finset.mem_univ i)
 12258    have h := hj.trans hi
 12259    unfold probeSpeedBudget
 12260    linarith
 12261  
 12262  theorem probe_clock_window_of_small_time (w : J → Coordinate4) {t : ℝ}
 12263      (ht : |t| ≤ probeTimeRadius w) : ProbeClockWindow w t := by
 12264    intro i j
 12265    have hb := probe_speed_budget_positive w
 12266    have h := mul_le_mul (probe_speed_le_budget w i j) ht (abs_nonneg t) hb.le
 12267    have hc : |covectorRead (w j) (probeDirections i)| * |t| ≤ 1 := by
 12268      simpa [probeTimeRadius,ne_of_gt hb] using h
 12269    have hnon : 0 ≤ |covectorRead (w j) (probeDirections i)| * |t| := by positivity
 12270    have hs : (|covectorRead (w j) (probeDirections i)| * |t|)^2 ≤ 1 := by nlinarith
 12271    simpa only [mul_pow,sq_abs] using hs
 12272  
 12273  theorem nonzero_probe_time_exists (w : J → Coordinate4) :
 12274      ∃ t : ℝ, t≠0 ∧ ProbeClockWindow w t := by
 12275    refine ⟨probeTimeRadius w,ne_of_gt (probe_time_radius_positive w),?_⟩
 12276    apply probe_clock_window_of_small_time
 12277    rw [abs_of_pos (probe_time_radius_positive w)]
 12278  
 12279  theorem noise_truncation_balance {noise C t : ℝ} (ht : t≠0) (hb : C*t^4=noise) :
 12280      noise/t^2+C*t^2=2*C*t^2 := by
 12281    rw [←hb]
 12282    field_simp [ht]
 12283    ring
 12284  
 12285  /-- Finite source reconstruction has a proved nonempty sampling interval for the Gibbs protocol. -/
 12286  theorem gibbs_source_error_on_explicit_window (k : J → ℝ) (hk : ∀ j, 0 < k j)
 12287      (w : J → Coordinate4) (g gi : Tensor4) {B G : ℝ} (hB : 0≤B)
 12288      (hg : ∀ i j, |g i j|≤G) (hgi : ∀ i j, |gi i j|≤B) :
 12289      ∃ C : ℝ, 0≤C ∧ ∀ (t noise : ℝ) (observed : ResponseSamples),
 12290        t≠0 → |t|≤probeTimeRadius w → 0≤noise →
 12291        (∀ i, |observed i-gibbsEntropyIncrement k w (probeDirections i) t|≤noise) →
 12292        TensorErrorBound ((1+8*G*B)*(3*(noise/t^2+C*t^2)/(2*Real.pi)))
 12293          (decodeSource g gi (fun i => observed i/t^2))
 12294          (decodeSource g gi (sampleResponse (probeEntropyResponse (fun j => gibbsSlope (k j)) w))) := by
 12295    obtain ⟨C,hC,h⟩ := gibbs_measured_source_error k hk w g gi hB hg hgi
 12296    exact ⟨C,hC,fun t noise observed ht htime hn hobs =>
 12297      h t noise observed ht hn (probe_clock_window_of_small_time w htime) hobs⟩
 12298  
 12299  #print axioms probeSpeedBudget
 12300  #print axioms probeTimeRadius
 12301  #print axioms probe_speed_budget_positive
 12302  #print axioms probe_time_radius_positive
 12303  #print axioms probe_speed_le_budget
 12304  #print axioms probe_clock_window_of_small_time
 12305  #print axioms nonzero_probe_time_exists
 12306  #print axioms noise_truncation_balance
 12307  #print axioms gibbs_source_error_on_explicit_window
 12308  end
 12309  end ChatgptAudit.GibbsWindow
 12310  ''',
 12311      "TGLExt/SelectedProbabilitySigma.lean":
 12312  r'''-- ---------------------------------------------------------------------
 12313  -- PEDRA DA BANCADA CHATGPT — LOTE 063..066 (09/09/2026, noite), transposta em 10/09/2026 (ENTREGA_067 = elo do lote)
 12314  -- Os 21 modulos restantes da bancada (elos 83 -> 93 -> 98 da cadeia de copias integradas; 77 ja na v338).
 12315  --   063 (6 modulos, 113 teoremas): RESPOSTA GIBBS ANTES DA FONTE — protocolo misto (W = X + Z, medicao Z, s = v^2 t^2):
 12316  --     igualdade das respostas de entropia e energia de referencia na ordem quadratica; a fonte calculada da resposta com
 12317  --     conservacao por closed/wave; o seletor transporta o registro; O LIMITE LOCAL DE INTERACOES EXTENSIVAS (Lean);
 12318  --     a lei fisica de area e a metrica seguem entradas. [DERIVED, escrito]: Araki/GNS, tempo global, KMS no fecho C*.
 12319  --   065 (10 modulos, 108 teoremas): estabilidade do prefixo do caracter, resolucao finita, controle de malha do
 12320  --     registro, cotas de erro da resposta finita, precisao finita de Gibbs misto, janela de amostragem; METRICA DE
 12321  --     FISHER-LORENTZ SELECIONADA, variacao da densidade de materia escalar, ponte Fisher-Gibbs, CONSERVACAO sigma.
 12322  --   066 (5 modulos, 67 teoremas): sigma DOS MESMOS P (phi_j = sqrt(P_j/(1 - P_s))), resposta de Gibbs ASSINADA (dois
 12323  --     sinais com probabilidades positivas), esperanca negativa renormalizada, cobertura, reconstrucao por DEZ LIMITES
 12324  --     (SignedGibbsFiniteRecord); T e entrada; nao se identifica o observavel com stress de QFT.
 12325  --   Estatuto: [REAL] o compilado; [INPUT] a lei de area, a metrica, T, a acao/particao; [DERIVED + KNOWN] Araki, GNS,
 12326  --   KMS C*; [OPEN] correspondencia geral de selecao/materia/protocolo/area, realizacao interagente, anomalias, UV.
 12327  --   As ENTREGAS 067..087 sao MATEMATICA ESCRITA REVISADA (CAS, sem Lean) — registradas no diario e no Atlas como
 12328  --   [DERIVED], nao como flags; a propria bancada: "nao promover demonstracoes escritas a flags de compilacao".
 12329  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (98 -> 93 -> 83 -> 77...),
 12330  --   77 ja no kernel pulados; 21/21 hashes lidos dos bytes; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 12331  --   21/21 contra o kernel v338, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 12332  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 12333  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 12334  -- ---------------------------------------------------------------------
 12335  import TGLExt.SelectedFisherLorentzMetric
 12336  import TGLExt.SigmaMatterConservation
 12337  
 12338  set_option autoImplicit false
 12339  set_option maxHeartbeats 2500000
 12340  namespace ChatgptAudit.SelectedSigma
 12341  open Matrix Filter Topology Set TGLExt ChatgptAudit
 12342    ChatgptAudit.Coherent023 ChatgptAudit.FiniteCoherentSource
 12343    ChatgptAudit.GravitationalRecord ChatgptAudit.GeneralMetric
 12344    ChatgptAudit.GeneralClausius ChatgptAudit.AngularTensorCodec
 12345    ChatgptAudit.ProbeSource ChatgptAudit.MixedGibbsGravity
 12346    ChatgptAudit.Micro021 ChatgptAudit.SelectedFisher ChatgptAudit.SigmaMatter
 12347  open scoped ContDiff
 12348  noncomputable section
 12349  variable {J : Type} [Fintype J] {U : Set Coordinate4}
 12350  
 12351  /-- The complement is read from the selected label itself. -/
 12352  def selectedComplement (P : SelectedProbabilityData (Option J) U) (x : Coordinate4) : ℝ :=
 12353    1-P.probabilities x P.selected
 12354  
 12355  def conditionalProbability (P : SelectedProbabilityData (Option J) U) (j : J) (x : Coordinate4) : ℝ :=
 12356    P.probabilities x (some j)/selectedComplement P x
 12357  
 12358  def sigmaPotential (P : SelectedProbabilityData (Option J) U) (j : J) (x : Coordinate4) : ℝ :=
 12359    Real.sqrt (conditionalProbability P j x)
 12360  
 12361  def sigmaCovectors (P : SelectedProbabilityData (Option J) U) : J → CovectorField4 :=
 12362    potentialFamily (sigmaPotential P)
 12363  
 12364  theorem conditional_probability_none (P : SelectedProbabilityData (Option J) U)
 12365      (hsel : P.selected=none) (j : J) (x : Coordinate4) :
 12366      conditionalProbability P j x=P.probabilities x (some j)/(1-P.probabilities x none) := by
 12367    simp only [conditionalProbability,selectedComplement,hsel]
 12368  
 12369  theorem selected_complement_sum (P : SelectedProbabilityData (Option J) U)
 12370      (hsel : P.selected=none) (x : Coordinate4) :
 12371      selectedComplement P x=∑ j, P.probabilities x (some j) := by
 12372    have hn := P.normalized x
 12373    rw [Fintype.sum_option] at hn
 12374    dsimp [selectedComplement]
 12375    rw [hsel]
 12376    linarith
 12377  
 12378  variable [Nonempty J]
 12379  
 12380  theorem selected_complement_positive (P : SelectedProbabilityData (Option J) U)
 12381      (hsel : P.selected=none) (x : Coordinate4) (hx : x∈U) :
 12382      0<selectedComplement P x := by
 12383    rw [selected_complement_sum P hsel x]
 12384    exact Finset.sum_pos (fun j _ => P.positive x hx (some j)) Finset.univ_nonempty
 12385  
 12386  theorem conditional_probability_positive (P : SelectedProbabilityData (Option J) U)
 12387      (hsel : P.selected=none) (j : J) (x : Coordinate4) (hx : x∈U) :
 12388      0<conditionalProbability P j x :=
 12389    div_pos (P.positive x hx (some j)) (selected_complement_positive P hsel x hx)
 12390  
 12391  theorem conditional_probability_normalized (P : SelectedProbabilityData (Option J) U)
 12392      (hsel : P.selected=none) (x : Coordinate4) (hx : x∈U) :
 12393      ∑ j, conditionalProbability P j x=1 := by
 12394    simp only [conditionalProbability]
 12395    rw [← Finset.sum_div,← selected_complement_sum P hsel x]
 12396    exact div_self (ne_of_gt (selected_complement_positive P hsel x hx))
 12397  
 12398  theorem conditional_probability_smooth (P : SelectedProbabilityData (Option J) U)
 12399      (hsel : P.selected=none) (j : J) :
 12400      ContDiffOn ℝ ∞ (conditionalProbability P j) U := by
 12401    apply (P.smooth (some j)).div (contDiffOn_const.sub (P.smooth P.selected))
 12402    intro x hx
 12403    exact ne_of_gt (selected_complement_positive P hsel x hx)
 12404  
 12405  theorem sigma_potential_positive (P : SelectedProbabilityData (Option J) U)
 12406      (hsel : P.selected=none) (j : J) (x : Coordinate4) (hx : x∈U) :
 12407      0<sigmaPotential P j x :=
 12408    Real.sqrt_pos.2 (conditional_probability_positive P hsel j x hx)
 12409  
 12410  theorem sigma_potential_square (P : SelectedProbabilityData (Option J) U)
 12411      (hsel : P.selected=none) (j : J) (x : Coordinate4) (hx : x∈U) :
 12412      (sigmaPotential P j x)^2=conditionalProbability P j x :=
 12413    Real.sq_sqrt (le_of_lt (conditional_probability_positive P hsel j x hx))
 12414  
 12415  theorem sigma_potential_normalized (P : SelectedProbabilityData (Option J) U)
 12416      (hsel : P.selected=none) (x : Coordinate4) (hx : x∈U) :
 12417      ∑ j, (sigmaPotential P j x)^2=1 := by
 12418    simp_rw [sigma_potential_square P hsel _ x hx]
 12419    exact conditional_probability_normalized P hsel x hx
 12420  
 12421  theorem sigma_potential_smooth (P : SelectedProbabilityData (Option J) U)
 12422      (hsel : P.selected=none) (j : J) :
 12423      ContDiffOn ℝ ∞ (sigmaPotential P j) U :=
 12424    (conditional_probability_smooth P hsel j).sqrt
````
