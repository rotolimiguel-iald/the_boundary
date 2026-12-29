<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 17 de 484 · reading edition, part 17 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 19.021 a 20.321 do um.py; bytes [1222511, 1293370) da fonte (o original exato desta faixa: `curl -L -r 1222511-1293369 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0016.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0018.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0017.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 19021    rw [he]
 19022    exact modular_scaled p _ hp (state_curve_base_normalized X) (X.trace_one _)
 19023  
 19024  theorem dilated_quadratic_preserved (f : ℝ → ℝ) (c : ℝ)
 19025      (hf : Tendsto (fun t => f t/t^2) (𝓝[<] 0) (𝓝 c)) :
 19026      Tendsto (fun t => ((1/2 : ℝ)*f (Real.sqrt 2*t))/t^2) (𝓝[<] 0) (𝓝 c) := by
 19027    have he : (fun t => ((1/2 : ℝ)*f (Real.sqrt 2*t))/t^2) =
 19028        (fun t => f (Real.sqrt 2*t)/(Real.sqrt 2*t)^2) := by
 19029      funext t
 19030      rw [mul_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
 19031      ring
 19032    rw [he]
 19033    exact hf.comp dilation_tendsto_past
 19034  
 19035  theorem mixed_entropy_quadratic_limit (q : ι → ℝ) (hq : ∑ i, q i = 1)
 19036      {p : κ → ℝ} (X : DiagonalStateCurve p) (c : ℝ)
 19037      (h : Tendsto (fun t => (finiteEntropy (X.weights t)-finiteEntropy p)/t^2)
 19038        (𝓝[<] 0) (𝓝 c)) :
 19039      Tendsto (fun t => (finiteEntropy ((mixedCurve q hq X).weights t)-
 19040        finiteEntropy (mixedWeights q p))/t^2) (𝓝[<] 0) (𝓝 c) := by
 19041    simp only [mixed_entropy_increment]
 19042    exact dilated_quadratic_preserved _ c h
 19043  
 19044  theorem mixed_modular_quadratic_limit (q : ι → ℝ) (hq : ∑ i, q i = 1)
 19045      {p : κ → ℝ} (X : DiagonalStateCurve p) (hp : ∀ j, 0 < p j) (c : ℝ)
 19046      (h : Tendsto (fun t => modularIncrement p (X.weights t)/t^2)
 19047        (𝓝[<] 0) (𝓝 c)) :
 19048      Tendsto (fun t => modularIncrement (mixedWeights q p)
 19049        ((mixedCurve q hq X).weights t)/t^2) (𝓝[<] 0) (𝓝 c) := by
 19050    simp only [mixed_modular_increment q hq X hp]
 19051    exact dilated_quadratic_preserved _ c h
 19052  
 19053  theorem mixed_joint_entropy_limit (q : ι → ℝ) (hq : ∑ i, q i = 1)
 19054      (C : UnitaryLabelData κ) (frequency : κ → ℝ) :
 19055      Tendsto (fun t => (finiteEntropy ((mixedCurve q hq
 19056        (jointUnitaryCurve C frequency)).weights t)-finiteEntropy (mixedWeights q (jointBase C)))/t^2)
 19057        (𝓝[<] 0) (𝓝 (jointResponse C frequency)) :=
 19058    mixed_entropy_quadratic_limit q hq (jointUnitaryCurve C frequency) (jointResponse C frequency)
 19059      (joint_entropy_quadratic_limit C frequency)
 19060  
 19061  theorem mixed_joint_modular_limit (q : ι → ℝ) (hq : ∑ i, q i = 1)
 19062      (C : UnitaryLabelData κ) (frequency : κ → ℝ) :
 19063      Tendsto (fun t => modularIncrement (mixedWeights q (jointBase C))
 19064        ((mixedCurve q hq (jointUnitaryCurve C frequency)).weights t)/t^2)
 19065        (𝓝[<] 0) (𝓝 (jointResponse C frequency)) :=
 19066    mixed_modular_quadratic_limit q hq (jointUnitaryCurve C frequency) (joint_base_positive C)
 19067      (jointResponse C frequency) (joint_modular_quadratic_limit C frequency)
 19068  
 19069  theorem mixed_joint_weights_nonnegative (q : ι → ℝ) (hq : ∑ i, q i = 1)
 19070      (hqp : ∀ i, 0 ≤ q i) (C : UnitaryLabelData κ) (frequency : κ → ℝ) (t : ℝ) :
 19071      ∀ k, 0 ≤ (mixedCurve q hq (jointUnitaryCurve C frequency)).weights t k := by
 19072    intro k
 19073    cases k with
 19074    | inl i => exact mul_nonneg (by norm_num) (hqp i)
 19075    | inr j =>
 19076      exact mul_nonneg (by norm_num) (joint_weights_nonnegative C frequency (Real.sqrt 2*t) j)
 19077  
 19078  #print axioms mixedWeights
 19079  #print axioms mixed_weights_normalized
 19080  #print axioms mixed_weights_positive
 19081  #print axioms mixed_static_readout
 19082  #print axioms mixed_dynamic_readout
 19083  #print axioms dilation_tendsto_past
 19084  #print axioms dilated_weight_derivative
 19085  #print axioms mixedCurve
 19086  #print axioms mixed_curve_positive_near
 19087  #print axioms mixed_tangent_zero
 19088  #print axioms finite_entropy_scaled
 19089  #print axioms mixed_entropy
 19090  #print axioms mixed_entropy_increment
 19091  #print axioms modular_scaled
 19092  #print axioms mixed_modular_increment
 19093  #print axioms dilated_quadratic_preserved
 19094  #print axioms mixed_entropy_quadratic_limit
 19095  #print axioms mixed_modular_quadratic_limit
 19096  #print axioms mixed_joint_entropy_limit
 19097  #print axioms mixed_joint_modular_limit
 19098  #print axioms mixed_joint_weights_nonnegative
 19099  end
 19100  end ChatgptAudit.StaticDynamic
 19101  ''',
 19102      "TGLExt/JointCurvatureVariation.lean":
 19103  r'''-- ---------------------------------------------------------------------
 19104  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 19105  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 19106  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 19107  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 19108  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 19109  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 19110  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 19111  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 19112  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 19113  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 19114  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 19115  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 19116  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 19117  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 19118  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 19119  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 19120  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 19121  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 19122  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 19123  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 19124  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 19125  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 19126  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 19127  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 19128  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 19129  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 19130  -- ---------------------------------------------------------------------
 19131  import TGLExt.CurvatureNonlinearVariation
 19132  import Mathlib.Analysis.Calculus.Deriv.Prod
 19133  
 19134  set_option autoImplicit false
 19135  set_option maxHeartbeats 2500000
 19136  namespace ChatgptAudit.JointCurvature
 19137  open Matrix Filter Topology Set ChatgptAudit.CurvedConnection
 19138  open scoped ContDiff
 19139  noncomputable section
 19140  
 19141  abbrev ParameterSpace := ℝ × Coordinate4
 19142  
 19143  def jointPartial (F : ParameterSpace → ℝ) (v : ParameterSpace) (z : ParameterSpace) : ℝ :=
 19144    fderiv ℝ F z v
 19145  
 19146  def JointSmoothConnectionOn (W : Set ParameterSpace) (Gamma : ℝ → ConnectionField4) : Prop :=
 19147    ∀ i a b, ContDiffOn ℝ ∞ (fun z : ParameterSpace => Gamma z.1 z.2 i a b) W
 19148  
 19149  def connectionTimeDerivative (Gamma : ℝ → ConnectionField4) (t : ℝ) : ConnectionField4 :=
 19150    fun x i a b => jointPartial (fun z => Gamma z.1 z.2 i a b) (1,0) (t,x)
 19151  
 19152  theorem joint_partial_smooth (W : Set ParameterSpace) (hW : IsOpen W)
 19153      (F : ParameterSpace → ℝ) (hF : ContDiffOn ℝ ∞ F W) (v : ParameterSpace) :
 19154      ContDiffOn ℝ ∞ (jointPartial F v) W := by
 19155    exact (hF.fderiv_of_isOpen hW (by simp)).clm_apply contDiffOn_const
 19156  
 19157  theorem joint_partial_second (F : ParameterSpace → ℝ) (z : ParameterSpace)
 19158      (hF : ContDiffAt ℝ ∞ F z) (v w : ParameterSpace) :
 19159      jointPartial (jointPartial F v) w z = fderiv ℝ (fderiv ℝ F) z w v := by
 19160    have hd : DifferentiableAt ℝ (fderiv ℝ F) z :=
 19161      (hF.fderiv_right (m := 1) (by
 19162        exact WithTop.coe_le_coe.mpr (show (2 : ℕ∞) ≤ ⊤ from le_top))).differentiableAt
 19163          (by norm_num)
 19164    unfold jointPartial
 19165    rw [fderiv_clm_apply hd (differentiableAt_const v)]
 19166    simp
 19167  
 19168  theorem joint_partials_commute (F : ParameterSpace → ℝ) (z : ParameterSpace)
 19169      (hF : ContDiffAt ℝ ∞ F z) (v w : ParameterSpace) :
 19170      jointPartial (jointPartial F v) w z = jointPartial (jointPartial F w) v z := by
 19171    rw [joint_partial_second F z hF v w, joint_partial_second F z hF w v]
 19172    exact (hF.isSymmSndFDerivAt (by
 19173      simp only [minSmoothness_of_isRCLikeNormedField]
 19174      exact WithTop.coe_le_coe.mpr le_top)).eq _ _
 19175  
 19176  theorem time_slice_derivative (F : ParameterSpace → ℝ) (t : ℝ) (x : Coordinate4)
 19177      (hF : DifferentiableAt ℝ F (t,x)) :
 19178      HasDerivAt (fun s => F (s,x)) (jointPartial F (1,0) (t,x)) t := by
 19179    have h := hF.hasFDerivAt.comp_hasDerivAt t
 19180      ((hasDerivAt_id t).prodMk (hasDerivAt_const t x))
 19181    simpa only [Function.comp_def, jointPartial, id_eq] using h
 19182  
 19183  theorem space_slice_partial (F : ParameterSpace → ℝ) (t : ℝ) (x : Coordinate4)
 19184      (hF : DifferentiableAt ℝ F (t,x)) (i : Fin 4) :
 19185      coordinatePartial (fun y => F (t,y)) x i =
 19186        jointPartial F (0,Pi.single i 1) (t,x) := by
 19187    have h := hF.hasFDerivAt.comp x
 19188      ((hasFDerivAt_const t x).prodMk (hasFDerivAt_id x))
 19189    simp only [Function.comp_def] at h
 19190    unfold coordinatePartial jointPartial
 19191    rw [h.fderiv]
 19192    rfl
 19193  
 19194  theorem time_derivative_of_space_partial
 19195      (W : Set ParameterSpace) (hW : IsOpen W) (F : ParameterSpace → ℝ)
 19196      (hF : ContDiffOn ℝ ∞ F W) (t : ℝ) (x : Coordinate4) (hz : (t,x)∈W) (i : Fin 4) :
 19197      HasDerivAt (fun s => coordinatePartial (fun y => F (s,y)) x i)
 19198        (coordinatePartial (fun y => jointPartial F (1,0) (t,y)) x i) t := by
 19199    have hfAt : ContDiffAt ℝ ∞ F (t,x) := (hF (t,x) hz).contDiffAt (hW.mem_nhds hz)
 19200    have hsAt : DifferentiableAt ℝ (jointPartial F (0,Pi.single i 1)) (t,x) :=
 19201      (((joint_partial_smooth W hW F hF (0,Pi.single i 1)) (t,x) hz).contDiffAt
 19202        (hW.mem_nhds hz)).differentiableAt (by simp)
 19203    have htAt : DifferentiableAt ℝ (jointPartial F (1,0)) (t,x) :=
 19204      (((joint_partial_smooth W hW F hF (1,0)) (t,x) hz).contDiffAt
 19205        (hW.mem_nhds hz)).differentiableAt (by simp)
 19206    have hd := time_slice_derivative (jointPartial F (0,Pi.single i 1)) t x hsAt
 19207    have hmem : ∀ᶠ s : ℝ in 𝓝 t, (s,x)∈W :=
 19208      (continuousAt_id.prodMk continuousAt_const).eventually (hW.mem_nhds hz)
 19209    have he : (fun s => coordinatePartial (fun y => F (s,y)) x i) =ᶠ[𝓝 t]
 19210        (fun s => jointPartial F (0,Pi.single i 1) (s,x)) := by
 19211      filter_upwards [hmem] with s hs
 19212      exact space_slice_partial F s x
 19213        (((hF (s,x) hs).contDiffAt (hW.mem_nhds hs)).differentiableAt (by simp)) i
 19214    have H := hd.congr_of_eventuallyEq he
 19215    convert! H using 1
 19216    rw [space_slice_partial (jointPartial F (1,0)) t x htAt i]
 19217    exact (joint_partials_commute F (t,x) hfAt (0,Pi.single i 1) (1,0)).symm
 19218  
 19219  theorem connection_parameter_derivative
 19220      (W : Set ParameterSpace) (hW : IsOpen W) (Gamma : ℝ → ConnectionField4)
 19221      (hG : JointSmoothConnectionOn W Gamma) (t : ℝ) (x : Coordinate4)
 19222      (hz : (t,x)∈W) (i a b : Fin 4) :
 19223      HasDerivAt (fun s => Gamma s x i a b) (connectionTimeDerivative Gamma t x i a b) t :=
 19224    time_slice_derivative (fun z => Gamma z.1 z.2 i a b) t x
 19225      (((hG i a b (t,x) hz).contDiffAt (hW.mem_nhds hz)).differentiableAt (by simp))
 19226  
 19227  theorem connection_first_jet_parameter_derivative
 19228      (W : Set ParameterSpace) (hW : IsOpen W) (Gamma : ℝ → ConnectionField4)
 19229      (hG : JointSmoothConnectionOn W Gamma) (t : ℝ) (x : Coordinate4)
 19230      (hz : (t,x)∈W) (i j a b : Fin 4) :
 19231      HasDerivAt (fun s => connectionFirstJet (Gamma s) x i j a b)
 19232        (connectionFirstJet (connectionTimeDerivative Gamma t) x i j a b) t :=
 19233    time_derivative_of_space_partial W hW (fun z => Gamma z.1 z.2 j a b) (hG j a b)
 19234      t x hz i
 19235  
 19236  theorem curvature_of_joint_family_derivative
 19237      (W : Set ParameterSpace) (hW : IsOpen W) (Gamma : ℝ → ConnectionField4)
 19238      (hG : JointSmoothConnectionOn W Gamma) (t : ℝ) (x : Coordinate4)
 19239      (hz : (t,x)∈W) (i j a b : Fin 4) :
 19240      HasDerivAt (fun s => coordinateCurvature (Gamma s) x i j a b)
 19241        (curvatureVariation (Gamma t) (connectionTimeDerivative Gamma t) x i j a b) t := by
 19242    have hjet := connection_first_jet_parameter_derivative W hW Gamma hG t x hz
 19243    have hd := connection_parameter_derivative W hW Gamma hG t x hz
 19244    have hp (i j : Fin 4) := HasDerivAt.fun_sum (u := Finset.univ)
 19245      (fun k _ => (hd i a k).mul (hd j k b))
 19246    have H := ((hjet i j a b).sub (hjet j i a b)).add (hp i j) |>.sub (hp j i)
 19247    convert! H using 1
 19248    simp only [curvatureVariation, Matrix.add_apply, Matrix.sub_apply, Matrix.mul_apply,
 19249      Finset.sum_add_distrib]
 19250    ring
 19251  
 19252  theorem ricci_of_joint_family_derivative
 19253      (W : Set ParameterSpace) (hW : IsOpen W) (Gamma : ℝ → ConnectionField4)
 19254      (hG : JointSmoothConnectionOn W Gamma) (t : ℝ) (x : Coordinate4)
 19255      (hz : (t,x)∈W) (b j : Fin 4) :
 19256      HasDerivAt (fun s => coordinateRicci (Gamma s) x b j)
 19257        (ricciVariation (Gamma t) (connectionTimeDerivative Gamma t) x b j) t := by
 19258    simpa only [coordinateRicci, ricciVariation] using
 19259      HasDerivAt.fun_sum (u := Finset.univ)
 19260        (fun a _ => curvature_of_joint_family_derivative W hW Gamma hG t x hz a j a b)
 19261  
 19262  #print axioms ParameterSpace
 19263  #print axioms jointPartial
 19264  #print axioms JointSmoothConnectionOn
 19265  #print axioms connectionTimeDerivative
 19266  #print axioms joint_partial_smooth
 19267  #print axioms joint_partial_second
 19268  #print axioms joint_partials_commute
 19269  #print axioms time_slice_derivative
 19270  #print axioms space_slice_partial
 19271  #print axioms time_derivative_of_space_partial
 19272  #print axioms connection_parameter_derivative
 19273  #print axioms connection_first_jet_parameter_derivative
 19274  #print axioms curvature_of_joint_family_derivative
 19275  #print axioms ricci_of_joint_family_derivative
 19276  end
 19277  end ChatgptAudit.JointCurvature
 19278  ''',
 19279      "TGLExt/PauliInteractionWitness.lean":
 19280  r'''-- ---------------------------------------------------------------------
 19281  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 19282  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 19283  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 19284  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 19285  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 19286  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 19287  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 19288  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 19289  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 19290  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 19291  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 19292  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 19293  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 19294  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 19295  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 19296  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 19297  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 19298  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 19299  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 19300  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 19301  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 19302  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 19303  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 19304  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 19305  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 19306  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 19307  -- ---------------------------------------------------------------------
 19308  import TGLExt.SummablePauliInteraction
 19309  import TGLExt.ChainLocality
 19310  
 19311  set_option autoImplicit false
 19312  set_option maxHeartbeats 1200000
 19313  
 19314  namespace ChatgptAudit.InteractionWitness
 19315  open TGLExt ChatgptAudit ChatgptAudit.Observable035
 19316    ChatgptAudit.SummableInteraction
 19317  noncomputable section
 19318  
 19319  def interactionProbe (P : SiteProfile) (j : ℕ) : InteractionOperator P :=
 19320    sitePauliY P j * sitePauliX P (j+1)
 19321  
 19322  theorem interaction_probe_mem_factor (P : SiteProfile) (j : ℕ) :
 19323      interactionProbe P j ∈ theFactorObject P :=
 19324    mul_mem (site_pauli_y_mem_factor P j) (site_pauli_x_mem_factor P (j+1))
 19325  
 19326  theorem bond_times_probe (P : SiteProfile) (j : ℕ) :
 19327      pauliBond P j * interactionProbe P j = Complex.I • sitePauliZ P j := by
 19328    have hc := (site_pauli_xy_commute P (Nat.ne_of_gt (Nat.lt_succ_self j))).eq
 19329    unfold pauliBond interactionProbe
 19330    calc
 19331      sitePauliX P j * sitePauliX P (j+1) * (sitePauliY P j * sitePauliX P (j+1)) =
 19332          sitePauliX P j * (sitePauliX P (j+1) * sitePauliY P j) * sitePauliX P (j+1) := by noncomm_ring
 19333      _ = sitePauliX P j * (sitePauliY P j * sitePauliX P (j+1)) * sitePauliX P (j+1) := by rw [hc]
 19334      _ = (sitePauliX P j * sitePauliY P j) *
 19335          (sitePauliX P (j+1) * sitePauliX P (j+1)) := by noncomm_ring
 19336      _ = Complex.I • sitePauliZ P j := by rw [site_pauli_xy, site_pauli_x_square, mul_one]
 19337  
 19338  theorem probe_times_bond (P : SiteProfile) (j : ℕ) :
 19339      interactionProbe P j * pauliBond P j = (-Complex.I) • sitePauliZ P j := by
 19340    have hc := (site_pauli_xx_commute P (Nat.ne_of_gt (Nat.lt_succ_self j))).eq
 19341    unfold pauliBond interactionProbe
 19342    calc
 19343      sitePauliY P j * sitePauliX P (j+1) * (sitePauliX P j * sitePauliX P (j+1)) =
 19344          sitePauliY P j * (sitePauliX P (j+1) * sitePauliX P j) * sitePauliX P (j+1) := by noncomm_ring
 19345      _ = sitePauliY P j * (sitePauliX P j * sitePauliX P (j+1)) * sitePauliX P (j+1) := by rw [hc]
 19346      _ = (sitePauliY P j * sitePauliX P j) *
 19347          (sitePauliX P (j+1) * sitePauliX P (j+1)) := by noncomm_ring
 19348      _ = (-Complex.I) • sitePauliZ P j := by rw [site_pauli_yx, site_pauli_x_square, mul_one]
 19349  
 19350  theorem bond_not_in_centralizer (P : SiteProfile) (j : ℕ) (hp : P.w j ≠ 1/2) :
 19351      pauliBond P j ∉ omegaCentralizer P := by
 19352    intro h
 19353    have he := h.2 (interactionProbe P j) (interaction_probe_mem_factor P j)
 19354    rw [bond_times_probe, probe_times_bond, ChatgptAudit.Density033.omega_state_smul,
 19355      ChatgptAudit.Density033.omega_state_smul, site_pauli_z_state] at he
 19356    have him := congrArg Complex.im he
 19357    norm_num [Complex.mul_im] at him
 19358    apply hp
 19359    linarith
 19360  
 19361  theorem first_prefix_is_one_bond (P : SiteProfile) (c : ℕ → ℝ) (hc : c 0=1) :
 19362      interactionPrefix P c 1 = pauliBond P 0 := by
 19363    simp [interactionPrefix, interactionTerm, hc]
 19364  
 19365  theorem first_prefix_not_in_centralizer (P : SiteProfile) (c : ℕ → ℝ)
 19366      (hc : c 0=1) (hp : P.w 0≠1/2) :
 19367      interactionPrefix P c 1 ∉ omegaCentralizer P := by
 19368    rw [first_prefix_is_one_bond P c hc]
 19369    exact bond_not_in_centralizer P 0 hp
 19370  
 19371  theorem interaction_pauli_xz :
 19372      pauliXMatrix * pauliZMatrix = (-Complex.I) • pauliYMatrix := by
 19373    ext i j
 19374    fin_cases i <;> fin_cases j <;>
 19375      norm_num [pauliXMatrix,pauliYMatrix,pauliZMatrix,Matrix.mul_apply,
 19376        Fin.sum_univ_two,Matrix.smul_apply]
 19377  
 19378  theorem interaction_pauli_zx :
 19379      pauliZMatrix * pauliXMatrix = Complex.I • pauliYMatrix := by
 19380    ext i j
 19381    fin_cases i <;> fin_cases j <;>
 19382      norm_num [pauliXMatrix,pauliYMatrix,pauliZMatrix,Matrix.mul_apply,
 19383        Fin.sum_univ_two,Matrix.smul_apply]
 19384  
 19385  theorem interaction_site_xz (P : SiteProfile) (j : ℕ) :
 19386      sitePauliX P j * sitePauliZ P j = (-Complex.I) • sitePauliY P j := by
 19387    change siteOperator P j pauliXMatrix * siteOperator P j pauliZMatrix = _
 19388    rw [← siteOperator_mul, interaction_pauli_xz, site_operator_smul]
 19389    rfl
 19390  
 19391  theorem interaction_site_zx (P : SiteProfile) (j : ℕ) :
 19392      sitePauliZ P j * sitePauliX P j = Complex.I • sitePauliY P j := by
 19393    change siteOperator P j pauliZMatrix * siteOperator P j pauliXMatrix = _
 19394    rw [← siteOperator_mul, interaction_pauli_zx, site_operator_smul]
 19395    rfl
 19396  
 19397  theorem bond_times_left_z (P : SiteProfile) (j : ℕ) :
 19398      pauliBond P j * sitePauliZ P j = (-Complex.I) • interactionProbe P j := by
 19399    have hc : sitePauliX P (j+1) * sitePauliZ P j =
 19400        sitePauliZ P j * sitePauliX P (j+1) :=
 19401      siteOperators_commute (Nat.ne_of_gt (Nat.lt_succ_self j)) _ _
 19402    unfold pauliBond interactionProbe
 19403    rw [mul_assoc, hc, ← mul_assoc, interaction_site_xz, smul_mul_assoc]
 19404  
 19405  theorem left_z_times_bond (P : SiteProfile) (j : ℕ) :
 19406      sitePauliZ P j * pauliBond P j = Complex.I • interactionProbe P j := by
 19407    unfold pauliBond interactionProbe
 19408    rw [← mul_assoc, interaction_site_zx, smul_mul_assoc]
 19409  
 19410  theorem bond_left_commutator (P : SiteProfile) (j : ℕ) :
 19411      pauliBond P j * sitePauliZ P j - sitePauliZ P j * pauliBond P j =
 19412        (-2*Complex.I) • interactionProbe P j := by
 19413    rw [bond_times_left_z, left_z_times_bond, ← sub_smul]
 19414    congr 1
 19415    ring
 19416  
 19417  theorem probe_times_right_z (P : SiteProfile) (j : ℕ) :
 19418      interactionProbe P j * sitePauliZ P (j+1) =
 19419        (-Complex.I) • (sitePauliY P j * sitePauliY P (j+1)) := by
 19420    unfold interactionProbe
 19421    rw [mul_assoc, interaction_site_xz, mul_smul_comm]
 19422  
 19423  theorem right_z_times_probe (P : SiteProfile) (j : ℕ) :
 19424      sitePauliZ P (j+1) * interactionProbe P j =
 19425        Complex.I • (sitePauliY P j * sitePauliY P (j+1)) := by
 19426    have hc : sitePauliZ P (j+1) * sitePauliY P j =
 19427        sitePauliY P j * sitePauliZ P (j+1) :=
 19428      siteOperators_commute (Nat.ne_of_gt (Nat.lt_succ_self j)) _ _
 19429    unfold interactionProbe
 19430    rw [← mul_assoc, hc, mul_assoc, interaction_site_zx, mul_smul_comm]
 19431  
 19432  theorem probe_right_commutator (P : SiteProfile) (j : ℕ) :
 19433      interactionProbe P j * sitePauliZ P (j+1) -
 19434        sitePauliZ P (j+1) * interactionProbe P j =
 19435        (-2*Complex.I) • (sitePauliY P j * sitePauliY P (j+1)) := by
 19436    rw [probe_times_right_z, right_z_times_probe, ← sub_smul]
 19437    congr 1
 19438    ring
 19439  
 19440  theorem bond_double_commutator (P : SiteProfile) (j : ℕ) :
 19441      (pauliBond P j * sitePauliZ P j - sitePauliZ P j * pauliBond P j) *
 19442          sitePauliZ P (j+1) -
 19443        sitePauliZ P (j+1) *
 19444          (pauliBond P j * sitePauliZ P j - sitePauliZ P j * pauliBond P j) =
 19445        (-4 : ℂ) • (sitePauliY P j * sitePauliY P (j+1)) := by
 19446    rw [bond_left_commutator, smul_mul_assoc, mul_smul_comm,
 19447      ← smul_sub, probe_right_commutator, smul_smul]
 19448    congr 1
 19449    calc
 19450      _ = (4 : ℂ) * (Complex.I * Complex.I) := by ring
 19451      _ = -4 := by norm_num
 19452  
 19453  theorem tower_operator_one_ne_zero (P : SiteProfile) :
 19454      (1 : InteractionOperator P)≠0 := by
 19455    intro h
 19456    have he := congrArg (fun A : InteractionOperator P => A (hOmega P)) h
 19457    change hOmega P = 0 at he
 19458    have hn := hOmega_norm (P := P)
 19459    rw [he, norm_zero] at hn
 19460    norm_num at hn
 19461  
 19462  theorem two_site_yy_square (P : SiteProfile) (j : ℕ) :
 19463      (sitePauliY P j * sitePauliY P (j+1)) *
 19464        (sitePauliY P j * sitePauliY P (j+1)) = 1 := by
 19465    have hc := (site_pauli_yy_commute P (Nat.ne_of_lt (Nat.lt_succ_self j))).eq
 19466    calc
 19467      (sitePauliY P j * sitePauliY P (j+1)) * (sitePauliY P j * sitePauliY P (j+1)) =
 19468        sitePauliY P j * (sitePauliY P (j+1) * sitePauliY P j) * sitePauliY P (j+1) := by noncomm_ring
 19469      _ = sitePauliY P j * (sitePauliY P j * sitePauliY P (j+1)) * sitePauliY P (j+1) := by rw [← hc]
 19470      _ = (sitePauliY P j * sitePauliY P j) * (sitePauliY P (j+1) * sitePauliY P (j+1)) := by noncomm_ring
 19471      _ = 1 := by rw [site_pauli_y_square, site_pauli_y_square, one_mul]
 19472  
 19473  theorem bond_double_commutator_ne_zero (P : SiteProfile) (j : ℕ) :
 19474      (pauliBond P j * sitePauliZ P j - sitePauliZ P j * pauliBond P j) *
 19475          sitePauliZ P (j+1) -
 19476        sitePauliZ P (j+1) *
 19477          (pauliBond P j * sitePauliZ P j - sitePauliZ P j * pauliBond P j) ≠ 0 := by
 19478    rw [bond_double_commutator]
 19479    intro h
 19480    have hy : sitePauliY P j * sitePauliY P (j+1)=0 :=
 19481      (smul_eq_zero.mp h).resolve_left (by norm_num)
 19482    have hs := two_site_yy_square P j
 19483    rw [hy, zero_mul] at hs
 19484    exact tower_operator_one_ne_zero P hs.symm
 19485  
 19486  
 19487  def singleBondCoupling (j : ℕ) : ℝ := if j=0 then 1 else 0
 19488  
 19489  theorem single_bond_coupling_summable :
 19490      Summable (fun j => |singleBondCoupling j|) := by
 19491    have he : (fun j => |singleBondCoupling j|) =
 19492        (fun j : ℕ => if j=0 then (1 : ℝ) else 0) := by
 19493      funext j
 19494      by_cases h : j=0 <;> simp [singleBondCoupling, h]
 19495    rw [he]
 19496    exact (hasSum_ite_eq (0 : ℕ) (1 : ℝ)).summable
 19497  
 19498  theorem single_bond_limit (P : SiteProfile) :
 19499      interactionLimit P singleBondCoupling = pauliBond P 0 := by
 19500    have he : interactionTerm P singleBondCoupling =
 19501        (fun j : ℕ => if j=0 then pauliBond P 0 else 0) := by
 19502      funext j
 19503      by_cases h : j=0
 19504      · subst j
 19505        simp [interactionTerm, singleBondCoupling]
 19506      · simp [interactionTerm, singleBondCoupling, h]
 19507    unfold interactionLimit
 19508    rw [he]
 19509    exact (hasSum_ite_eq (0 : ℕ) (pauliBond P 0)).tsum_eq
 19510  
 19511  theorem single_bond_limit_not_in_centralizer (P : SiteProfile) (hp : P.w 0≠1/2) :
 19512      interactionLimit P singleBondCoupling ∉ omegaCentralizer P := by
 19513    rw [single_bond_limit]
 19514    exact bond_not_in_centralizer P 0 hp
 19515  
 19516  theorem single_bond_limit_interacts (P : SiteProfile) :
 19517      (interactionLimit P singleBondCoupling * sitePauliZ P 0 -
 19518          sitePauliZ P 0 * interactionLimit P singleBondCoupling) * sitePauliZ P 1 -
 19519        sitePauliZ P 1 * (interactionLimit P singleBondCoupling * sitePauliZ P 0 -
 19520          sitePauliZ P 0 * interactionLimit P singleBondCoupling) ≠ 0 := by
 19521    rw [single_bond_limit]
 19522    exact bond_double_commutator_ne_zero P 0
 19523  
 19524  #print axioms interactionProbe
 19525  #print axioms interaction_probe_mem_factor
 19526  #print axioms bond_times_probe
 19527  #print axioms probe_times_bond
 19528  #print axioms bond_not_in_centralizer
 19529  #print axioms first_prefix_is_one_bond
 19530  #print axioms first_prefix_not_in_centralizer
 19531  #print axioms interaction_pauli_xz
 19532  #print axioms interaction_pauli_zx
 19533  #print axioms interaction_site_xz
 19534  #print axioms interaction_site_zx
 19535  #print axioms bond_times_left_z
 19536  #print axioms left_z_times_bond
 19537  #print axioms bond_left_commutator
 19538  #print axioms probe_times_right_z
 19539  #print axioms right_z_times_probe
 19540  #print axioms probe_right_commutator
 19541  #print axioms bond_double_commutator
 19542  #print axioms tower_operator_one_ne_zero
 19543  #print axioms two_site_yy_square
 19544  #print axioms bond_double_commutator_ne_zero
 19545  #print axioms singleBondCoupling
 19546  #print axioms single_bond_coupling_summable
 19547  #print axioms single_bond_limit
 19548  #print axioms single_bond_limit_not_in_centralizer
 19549  #print axioms single_bond_limit_interacts
 19550  end
 19551  end ChatgptAudit.InteractionWitness
 19552  ''',
 19553      "TGLExt/BoundedPerturbationCocycle.lean":
 19554  r'''-- ---------------------------------------------------------------------
 19555  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 19556  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 19557  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 19558  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 19559  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 19560  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 19561  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 19562  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 19563  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 19564  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 19565  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 19566  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 19567  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 19568  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 19569  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 19570  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 19571  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 19572  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 19573  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 19574  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 19575  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 19576  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 19577  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 19578  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 19579  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 19580  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 19581  -- ---------------------------------------------------------------------
 19582  import TGLExt.UnitaryDuhamel
 19583  
 19584  set_option autoImplicit false
 19585  set_option maxHeartbeats 1200000
 19586  namespace ChatgptAudit.BoundedPerturbation
 19587  open TGLExt Filter Topology Set ChatgptAudit.UnitaryDuhamel
 19588  noncomputable section
 19589  
 19590  def innerAction {P : SiteProfile} (H : Operator P) (t : ℝ) (A : Operator P) : Operator P :=
 19591    evolution H t * A * evolution H (-t)
 19592  
 19593  def boundedCocycle {P : SiteProfile} (H V : Operator P) (t : ℝ) : Operator P :=
 19594    evolution (H+V) t * evolution H (-t)
 19595  
 19596  theorem inner_action_zero {P : SiteProfile} (H A : Operator P) :
 19597      innerAction H 0 A = A := by simp [innerAction, evolution_zero]
 19598  
 19599  theorem inner_action_group {P : SiteProfile} (H A : Operator P) (s t : ℝ) :
 19600      innerAction H s (innerAction H t A) = innerAction H (s+t) A := by
 19601    unfold innerAction
 19602    rw [evolution_add H s t, show -(s+t) = -t + -s by ring, evolution_add]
 19603    simp only [mul_assoc]
 19604  
 19605  theorem inner_action_norm {P : SiteProfile} (H A : Operator P)
 19606      (hH : IsSelfAdjoint H) (t : ℝ) : ‖innerAction H t A‖ = ‖A‖ := by
 19607    unfold innerAction
 19608    rw [CStarRing.norm_mul_mem_unitary _ (evolution_unitary H hH (-t)),
 19609      CStarRing.norm_mem_unitary_mul _ (evolution_unitary H hH t)]
 19610  
 19611  theorem bounded_cocycle_zero {P : SiteProfile} (H V : Operator P) :
 19612      boundedCocycle H V 0 = 1 := by simp [boundedCocycle, evolution_zero]
 19613  
 19614  theorem bounded_cocycle_no_perturbation {P : SiteProfile} (H : Operator P) (t : ℝ) :
 19615      boundedCocycle H 0 t = 1 := by
 19616    simpa only [boundedCocycle, add_zero] using evolution_mul_neg H t
 19617  
 19618  theorem bounded_cocycle_unitary {P : SiteProfile} (H V : Operator P)
 19619      (hH : IsSelfAdjoint H) (hV : IsSelfAdjoint V) (t : ℝ) :
 19620      boundedCocycle H V t ∈ unitary _ :=
 19621    (unitary _).mul_mem (evolution_unitary (H+V) (hH.add hV) t)
 19622      (evolution_unitary H hH (-t))
 19623  
 19624  theorem bounded_cocycle_continuous {P : SiteProfile} (H V : Operator P) :
 19625      Continuous (boundedCocycle H V) := by
 19626    exact (evolution_continuous (H+V)).mul
 19627      ((evolution_continuous H).comp continuous_neg)
 19628  
 19629  /-- The genuine twisted law; no modular-fixed or commutation premise. -/
 19630  theorem bounded_cocycle_twisted {P : SiteProfile} (H V : Operator P) (s t : ℝ) :
 19631      boundedCocycle H V (s+t) =
 19632        boundedCocycle H V s * innerAction H s (boundedCocycle H V t) := by
 19633    calc
 19634      boundedCocycle H V (s+t) =
 19635          (evolution (H+V) s * evolution (H+V) t) *
 19636            (evolution H (-t) * evolution H (-s)) := by
 19637        unfold boundedCocycle
 19638        rw [evolution_add, show -(s+t) = -t + -s by ring, evolution_add]
 19639      _ = evolution (H+V) s * (evolution H (-s) * evolution H s) *
 19640          evolution (H+V) t * evolution H (-t) * evolution H (-s) := by
 19641        rw [evolution_neg_mul]
 19642        simp only [mul_one, mul_assoc]
 19643      _ = _ := by simp only [boundedCocycle, innerAction, mul_assoc]
 19644  
 19645  theorem bounded_cocycle_derivative_explicit {P : SiteProfile}
 19646      (H V : Operator P) (t : ℝ) :
 19647      HasDerivAt (boundedCocycle H V)
 19648        (evolution (H+V) t * (Complex.I • V) * evolution H (-t)) t := by
 19649    have hc : HasDerivAt (fun z : ℝ => -z) (-1 : ℝ) t := (hasDerivAt_id t).neg
 19650    have hneg := (evolution_derivative_left H (-t)).scomp t hc
 19651    have hp := (evolution_derivative_right (H+V) t).mul hneg
 19652    convert! hp using 1
 19653    simp only [Function.comp_apply, neg_smul, one_smul, smul_add, mul_add, mul_neg]
 19654    noncomm_ring
 19655  
 19656  theorem bounded_cocycle_derivative_right {P : SiteProfile}
 19657      (H V : Operator P) (t : ℝ) :
 19658      HasDerivAt (boundedCocycle H V)
 19659        (boundedCocycle H V t * innerAction H t (Complex.I • V)) t := by
 19660    have he : boundedCocycle H V t * innerAction H t (Complex.I • V) =
 19661        evolution (H+V) t * (Complex.I • V) * evolution H (-t) := by
 19662      calc
 19663        _ = evolution (H+V) t * (evolution H (-t) * evolution H t) *
 19664            (Complex.I • V) * evolution H (-t) := by
 19665          simp only [boundedCocycle, innerAction, mul_assoc]
 19666        _ = _ := by rw [evolution_neg_mul, mul_one]
 19667    rw [he]
 19668    exact bounded_cocycle_derivative_explicit H V t
 19669  
 19670  theorem bounded_cocycle_generator {P : SiteProfile} (H V : Operator P) :
 19671      HasDerivAt (boundedCocycle H V) (Complex.I • V) 0 := by
 19672    simpa only [bounded_cocycle_zero, inner_action_zero, one_mul] using
 19673      bounded_cocycle_derivative_right H V 0
 19674  
 19675  /-- Background-independent continuity with respect to a noncommuting potential. -/
 19676  theorem bounded_cocycle_perturbation_bound {P : SiteProfile} (H V W : Operator P)
 19677      (hH : IsSelfAdjoint H) (hV : IsSelfAdjoint V) (hW : IsSelfAdjoint W) (t : ℝ) :
 19678      ‖boundedCocycle H V t - boundedCocycle H W t‖ ≤ ‖V-W‖ * |t| := by
 19679    have he : boundedCocycle H V t - boundedCocycle H W t =
 19680        (evolution (H+V) t - evolution (H+W) t) * evolution H (-t) := by
 19681      simp only [boundedCocycle, sub_mul]
 19682    rw [he, CStarRing.norm_mul_mem_unitary _ (evolution_unitary H hH (-t))]
 19683    have h := unitary_duhamel_bound (H+V) (H+W) (hH.add hV) (hH.add hW) t
 19684    simpa only [add_sub_add_left_eq_sub] using h
 19685  
 19686  theorem bounded_cocycle_distance_from_one {P : SiteProfile} (H V : Operator P)
 19687      (hH : IsSelfAdjoint H) (hV : IsSelfAdjoint V) (t : ℝ) :
 19688      ‖boundedCocycle H V t - 1‖ ≤ ‖V‖ * |t| := by
 19689    simpa only [bounded_cocycle_no_perturbation, sub_zero] using
 19690      bounded_cocycle_perturbation_bound H V 0 hH hV (by change star (0 : Operator P) = 0; simp) t
 19691  
 19692  #print axioms innerAction
 19693  #print axioms boundedCocycle
 19694  #print axioms inner_action_zero
 19695  #print axioms inner_action_group
 19696  #print axioms inner_action_norm
 19697  #print axioms bounded_cocycle_zero
 19698  #print axioms bounded_cocycle_no_perturbation
 19699  #print axioms bounded_cocycle_unitary
 19700  #print axioms bounded_cocycle_continuous
 19701  #print axioms bounded_cocycle_twisted
 19702  #print axioms bounded_cocycle_derivative_explicit
 19703  #print axioms bounded_cocycle_derivative_right
 19704  #print axioms bounded_cocycle_generator
 19705  #print axioms bounded_cocycle_perturbation_bound
 19706  #print axioms bounded_cocycle_distance_from_one
 19707  end
 19708  end ChatgptAudit.BoundedPerturbation
 19709  ''',
 19710      "TGLExt/ScatteringOutcomeRecord.lean":
 19711  r'''-- ---------------------------------------------------------------------
 19712  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 19713  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 19714  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 19715  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 19716  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 19717  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 19718  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 19719  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 19720  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 19721  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 19722  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 19723  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 19724  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 19725  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 19726  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 19727  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 19728  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 19729  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 19730  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 19731  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 19732  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 19733  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 19734  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 19735  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 19736  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 19737  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 19738  -- ---------------------------------------------------------------------
 19739  import TGLExt.SelectionOutcomeRecord
 19740  
 19741  set_option autoImplicit false
 19742  set_option maxHeartbeats 600000
 19743  
 19744  namespace ChatgptAudit.ScatteringRecord
 19745  open Matrix Complex TGLExt ChatgptAudit.SelectionAngle ChatgptAudit.SelectionRecord
 19746    ChatgptAudit.Collapse057
 19747  open scoped ComplexOrder
 19748  noncomputable section
 19749  
 19750  /-- The outgoing column of the canonical S matrix for the incident channel e1. -/
 19751  def outgoingColumn (θ : ℝ) : Matrix (Fin 2) (Fin 1) ℂ :=
 19752    fun i _ => (Smat θ).mulVec e1 i
 19753  
 19754  theorem canonical_density_is_outgoing_outer_product (θ : ℝ) :
 19755      rhoOut θ = outgoingColumn θ * (outgoingColumn θ)ᴴ := by
 19756    rw [rhoOut_eq]
 19757    ext i j
 19758    fin_cases i <;> fin_cases j <;>
 19759      simp [outgoingColumn, Matrix.mul_apply, Matrix.conjTranspose_apply,
 19760        Smat_transmission, Smat_reflection, pow_two] <;>
 19761        simp only [← Complex.ofReal_cos, ← Complex.ofReal_sin, Complex.conj_ofReal, true_or]
 19762  
 19763  theorem canonical_scattering_density_positive (θ : ℝ) :
 19764      (rhoOut θ).PosSemidef := by
 19765    rw [canonical_density_is_outgoing_outer_product]
 19766    exact Matrix.posSemidef_self_mul_conjTranspose (outgoingColumn θ)
 19767  
 19768  /-- A genuine member of the canonical positive trace-one state type. -/
 19769  def scatteringDensity (θ : ℝ) : QubitDensity :=
 19770    ⟨rhoOut θ, canonical_scattering_density_positive θ, rhoOut_trace θ⟩
 19771  
 19772  /-- The selected probability is transmission for label 0, reflection for label 1. -/
 19773  def selectedProbability (p : ℝ) (outcome : Fin 2) : ℝ :=
 19774    if outcome = 0 then 1 - p else p
 19775  
 19776  def scatteringRecord (p : ℝ) (outcome : Fin 2) : WeightedPhaseRecord :=
 19777    ⟨selectedProbability p outcome, phaseReading (Smat (selectionAngle p)), outcome⟩
 19778  
 19779  /-- Reflection weight can be recovered from a branch weight only with its label. -/
 19780  def recoveredReflectionWeight (r : WeightedPhaseRecord) : ℝ :=
 19781    if r.outcome = 0 then 1 - r.weight else r.weight
 19782  
 19783  theorem selected_probabilities_normalized (p : ℝ) :
 19784      selectedProbability p 0 + selectedProbability p 1 = 1 := by
 19785    simp [selectedProbability]
 19786  
 19787  theorem selected_probability_range {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1)
 19788      (outcome : Fin 2) :
 19789      0 ≤ selectedProbability p outcome ∧ selectedProbability p outcome ≤ 1 := by
 19790    fin_cases outcome <;> simp [selectedProbability] <;> constructor <;> linarith
 19791  
 19792  theorem scattering_record_recovers_reflection_weight (p : ℝ) (outcome : Fin 2) :
 19793      recoveredReflectionWeight (scatteringRecord p outcome) = p := by
 19794    fin_cases outcome <;> simp [recoveredReflectionWeight, scatteringRecord, selectedProbability]
 19795  
 19796  theorem scattering_record_decodes_form_and_label (p : ℝ) (outcome : Fin 2) :
 19797      decodeRecord (scatteringRecord p outcome) = (Smat (selectionAngle p), outcome) := by
 19798    change (angularDecoder (phaseReading (Smat (selectionAngle p))), outcome) = _
 19799    rw [← angular_form_is_the_boundary_s_matrix]
 19800    rw [angular_family_reconstructed_from_one_selected_face]
 19801  
 19802  theorem canonical_branch_weight_is_selected_probability {p : ℝ}
 19803      (h0 : 0 ≤ p) (h1 : p ≤ 1) (outcome : Fin 2) :
 19804      branchWeight (rhoOut (selectionAngle p)) outcome =
 19805        (selectedProbability p outcome : ℂ) := by
 19806    fin_cases outcome
 19807    · change rhoOut (selectionAngle p) 0 0 = ((1 - p : ℝ) : ℂ)
 19808      rw [rhoOut_zero_zero]
 19809      exact_mod_cast selection_angle_transmission h0 h1
 19810    · change rhoOut (selectionAngle p) 1 1 = (p : ℂ)
 19811      rw [rhoOut_one_one]
 19812      exact_mod_cast selection_angle_reflection h0 h1
 19813  
 19814  theorem scattering_record_matches_canonical_branch {p : ℝ}
 19815      (h0 : 0 ≤ p) (h1 : p ≤ 1) (outcome : Fin 2) :
 19816      recordMatchesBranch (scatteringDensity (selectionAngle p)).val
 19817        (scatteringRecord p outcome) :=
 19818    canonical_branch_weight_is_selected_probability h0 h1 outcome
 19819  
 19820  theorem scattering_record_reconstructs_branch {p : ℝ}
 19821      (h0 : 0 ≤ p) (h1 : p ≤ 1) (outcome : Fin 2) :
 19822      ((scatteringRecord p outcome).weight : ℂ) • recordReadout (scatteringRecord p outcome) =
 19823        unnormalizedBranch (rhoOut (selectionAngle p)) outcome :=
 19824    by
 19825      rw [selective_branch_formula, canonical_branch_weight_is_selected_probability h0 h1 outcome]
 19826      rfl
 19827  
 19828  theorem scattering_record_normalizes_nonzero_branch {p : ℝ}
 19829      (h0 : 0 ≤ p) (h1 : p ≤ 1) (outcome : Fin 2)
 19830      (hp : selectedProbability p outcome ≠ 0) :
 19831      (branchWeight (rhoOut (selectionAngle p)) outcome)⁻¹ •
 19832        unnormalizedBranch (rhoOut (selectionAngle p)) outcome =
 19833          recordReadout (scatteringRecord p outcome) :=
 19834    by
 19835      apply normalized_branch_requires_nonzero_weight
 19836      rw [canonical_branch_weight_is_selected_probability h0 h1 outcome]
 19837      exact_mod_cast hp
 19838  
 19839  theorem scattering_record_zero_weight_zero_branch {p : ℝ}
 19840      (h0 : 0 ≤ p) (h1 : p ≤ 1) (outcome : Fin 2)
 19841      (hp : selectedProbability p outcome = 0) :
 19842      unnormalizedBranch (rhoOut (selectionAngle p)) outcome = 0 :=
 19843    by
 19844      apply zero_weight_is_no_normalized_branch
 19845      rw [canonical_branch_weight_is_selected_probability h0 h1 outcome, hp]
 19846      norm_num
 19847  
 19848  theorem fair_scattering_records_equal_fair_records (outcome : Fin 2) :
 19849      scatteringRecord (1 / 2) outcome = fairRecord outcome := by
 19850    fin_cases outcome <;> norm_num [scatteringRecord, selectedProbability, fairRecord, selectionRecord]
 19851  
 19852  theorem fair_scattering_labels_remain_distinct :
 19853      scatteringRecord (1 / 2) 0 ≠ scatteringRecord (1 / 2) 1 := by
 19854    rw [fair_scattering_records_equal_fair_records, fair_scattering_records_equal_fair_records]
 19855    exact fair_records_are_distinct
 19856  
 19857  theorem scattering_record_parameters_are_recovered (p : ℝ) (outcome : Fin 2) :
 19858      (recoveredReflectionWeight (scatteringRecord p outcome),
 19859        (scatteringRecord p outcome).outcome) = (p, outcome) := by
 19860    rw [scattering_record_recovers_reflection_weight]
 19861    rfl
 19862  
 19863  theorem scattering_record_separates_parameters {p q : ℝ} {i j : Fin 2}
 19864      (h : scatteringRecord p i = scatteringRecord q j) : p = q ∧ i = j := by
 19865    have hp := congrArg recoveredReflectionWeight h
 19866    rw [scattering_record_recovers_reflection_weight,
 19867      scattering_record_recovers_reflection_weight] at hp
 19868    exact ⟨hp, congrArg WeightedPhaseRecord.outcome h⟩
 19869  
 19870  
 19871  /-- Scattering convention: weight is the selected channel probability, not always reflection. -/
 19872  def readScatteringRecord (A : QubitMatrix) (outcome : Fin 2) : WeightedPhaseRecord :=
 19873    ⟨selectedProbability (reflectionWeight A) outcome, phaseReading A, outcome⟩
 19874  
 19875  def encodeScatteringOccurrence (x : AngularOccurrence) : WeightedPhaseRecord :=
 19876    readScatteringRecord x.1.val x.2
 19877  
 19878  theorem scattering_decode_encode_occurrence (x : AngularOccurrence) :
 19879      decodeRecord (encodeScatteringOccurrence x) = (x.1.val, x.2) := by
 19880    rcases x.1.property with ⟨θ, hθ⟩
 19881    change (angularDecoder (phaseReading x.1.val), x.2) = (x.1.val, x.2)
 19882    rw [hθ, angular_family_reconstructed_from_one_selected_face]
 19883  
 19884  theorem scattering_encode_injective : Function.Injective encodeScatteringOccurrence := by
 19885    intro x y h
 19886    have hd := congrArg decodeRecord h
 19887    rw [scattering_decode_encode_occurrence, scattering_decode_encode_occurrence] at hd
 19888    apply Prod.ext
 19889    · exact Subtype.ext (congrArg Prod.fst hd)
 19890    · exact congrArg (fun z : QubitMatrix × Fin 2 => z.2) hd
 19891  
 19892  theorem read_scattering_record_on_boundary {p : ℝ}
 19893      (h0 : 0 ≤ p) (h1 : p ≤ 1) (outcome : Fin 2) :
 19894      readScatteringRecord (Smat (selectionAngle p)) outcome = scatteringRecord p outcome := by
 19895    have hw : reflectionWeight (Smat (selectionAngle p)) = p :=
 19896      (the_selection_opens_the_boundary h0 h1).1
 19897    simp only [readScatteringRecord, scatteringRecord, hw]
 19898  
 19899  theorem scattering_record_round_trip {p : ℝ}
 19900      (h0 : 0 ≤ p) (h1 : p ≤ 1) (outcome : Fin 2) :
 19901      readScatteringRecord (decodeRecord (scatteringRecord p outcome)).1
 19902        (decodeRecord (scatteringRecord p outcome)).2 = scatteringRecord p outcome := by
 19903    rw [scattering_record_decodes_form_and_label]
 19904    exact read_scattering_record_on_boundary h0 h1 outcome
 19905  
 19906  theorem scattering_record_round_trip_on_admissible_image (r : WeightedPhaseRecord)
 19907      (h : ∃ x : AngularOccurrence, encodeScatteringOccurrence x = r) :
 19908      readScatteringRecord (decodeRecord r).1 (decodeRecord r).2 = r := by
 19909    rcases h with ⟨x, rfl⟩
 19910    rw [scattering_decode_encode_occurrence]
 19911    rfl
 19912  
 19913  theorem weight_conventions_differ_at_pure_transmission :
 19914      selectionRecord 0 0 ≠ scatteringRecord 0 0 := by
 19915    intro h
 19916    have hw := congrArg WeightedPhaseRecord.weight h
 19917    norm_num [selectionRecord, scatteringRecord, selectedProbability] at hw
 19918  
 19919  
 19920  /-- On the prepared principal family, selected weight and label already determine the form. -/
 19921  def decodePrincipalScattering (r : WeightedPhaseRecord) : QubitMatrix × Fin 2 :=
 19922    (Smat (selectionAngle (recoveredReflectionWeight r)), r.outcome)
 19923  
 19924  theorem selected_weight_and_label_reconstruct_principal_form (p : ℝ) (outcome : Fin 2) :
 19925      decodePrincipalScattering (scatteringRecord p outcome) =
 19926        (Smat (selectionAngle p), outcome) := by
 19927    unfold decodePrincipalScattering
 19928    rw [scattering_record_recovers_reflection_weight]
 19929    rfl
 19930  
 19931  theorem phase_and_weight_decoders_agree_on_principal_record (p : ℝ) (outcome : Fin 2) :
 19932      decodeRecord (scatteringRecord p outcome) =
 19933        decodePrincipalScattering (scatteringRecord p outcome) := by
 19934    rw [scattering_record_decodes_form_and_label,
 19935      selected_weight_and_label_reconstruct_principal_form]
 19936  
 19937  #print axioms outgoingColumn
 19938  #print axioms canonical_density_is_outgoing_outer_product
 19939  #print axioms canonical_scattering_density_positive
 19940  #print axioms scatteringDensity
 19941  #print axioms selectedProbability
 19942  #print axioms scatteringRecord
 19943  #print axioms recoveredReflectionWeight
 19944  #print axioms selected_probabilities_normalized
 19945  #print axioms selected_probability_range
 19946  #print axioms scattering_record_recovers_reflection_weight
 19947  #print axioms scattering_record_decodes_form_and_label
 19948  #print axioms canonical_branch_weight_is_selected_probability
 19949  #print axioms scattering_record_matches_canonical_branch
 19950  #print axioms scattering_record_reconstructs_branch
 19951  #print axioms scattering_record_normalizes_nonzero_branch
 19952  #print axioms scattering_record_zero_weight_zero_branch
 19953  #print axioms fair_scattering_records_equal_fair_records
 19954  #print axioms fair_scattering_labels_remain_distinct
 19955  #print axioms scattering_record_parameters_are_recovered
 19956  #print axioms scattering_record_separates_parameters
 19957  #print axioms readScatteringRecord
 19958  #print axioms encodeScatteringOccurrence
 19959  #print axioms scattering_decode_encode_occurrence
 19960  #print axioms scattering_encode_injective
 19961  #print axioms read_scattering_record_on_boundary
 19962  #print axioms scattering_record_round_trip
 19963  #print axioms scattering_record_round_trip_on_admissible_image
 19964  #print axioms weight_conventions_differ_at_pure_transmission
 19965  #print axioms decodePrincipalScattering
 19966  #print axioms selected_weight_and_label_reconstruct_principal_form
 19967  #print axioms phase_and_weight_decoders_agree_on_principal_record
 19968  
 19969  end
 19970  end ChatgptAudit.ScatteringRecord
 19971  ''',
 19972      "TGLExt/FisherCorrectedEinstein.lean":
 19973  r'''-- ---------------------------------------------------------------------
 19974  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 19975  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 19976  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 19977  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 19978  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 19979  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 19980  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 19981  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 19982  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 19983  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 19984  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 19985  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 19986  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 19987  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 19988  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 19989  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 19990  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 19991  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 19992  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 19993  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 19994  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 19995  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 19996  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 19997  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 19998  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 19999  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 20000  -- ---------------------------------------------------------------------
 20001  import TGLExt.GeneralMetricClausius
 20002  
 20003  set_option autoImplicit false
 20004  set_option maxHeartbeats 8500000
 20005  
 20006  namespace ChatgptAudit.FisherEinstein
 20007  open Matrix Filter Topology Set TGLExt ChatgptAudit.GeneralMetric
 20008    ChatgptAudit.GeneralClausius ChatgptAudit.Flow019 ChatgptAudit.Flow020 ChatgptAudit.Micro021
 20009  open scoped ContDiff Matrix.Norms.Elementwise
 20010  noncomputable section
 20011  
 20012  def informationStress (g F : TensorField4) : TensorField4 :=
 20013    fun x => F x - (Matrix.trace (metricInverse g x * F x) / 2) • g x
 20014  
 20015  def correctedStress (g T F : TensorField4) : TensorField4 :=
 20016    fun x => T x + (1 / (2*Real.pi)) • informationStress g F x
 20017  
 20018  theorem tensor_quad_add (A B : Tensor4) (v : Coordinate4) :
 20019      tensorQuad (A+B) v = tensorQuad A v + tensorQuad B v := by
 20020    simp only [tensorQuad, Matrix.add_mulVec, dotProduct_add]
 20021  
 20022  theorem tensor_quad_smul (A : Tensor4) (c : ℝ) (v : Coordinate4) :
 20023      tensorQuad (c • A) v = c * tensorQuad A v := by
 20024    simp only [tensorQuad, Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul]
 20025  
 20026  theorem information_stress_null_contraction (g F : TensorField4) (x v : Coordinate4)
 20027      (hn : tensorQuad (g x) v = 0) :
 20028      tensorQuad (informationStress g F x) v = tensorQuad (F x) v := by
 20029    rw [informationStress, tensorQuad_sub_smul, hn, mul_zero, sub_zero]
 20030  
 20031  theorem corrected_stress_null_contraction (g T F : TensorField4) (x v : Coordinate4)
 20032      (hn : tensorQuad (g x) v = 0) :
 20033      tensorQuad (correctedStress g T F x) v =
 20034        tensorQuad (T x) v + tensorQuad (F x) v / (2*Real.pi) := by
 20035    rw [correctedStress, tensor_quad_add, tensor_quad_smul,
 20036      information_stress_null_contraction g F x v hn]
 20037    ring
 20038  
 20039  theorem information_stress_symmetric (g F : TensorField4) (x : Coordinate4)
 20040      (hg : (g x)ᵀ = g x) (hF : (F x)ᵀ = F x) :
 20041      (informationStress g F x)ᵀ = informationStress g F x := by
 20042    simp only [informationStress, Matrix.transpose_sub, Matrix.transpose_smul, hg, hF]
 20043  
 20044  theorem corrected_stress_symmetric (g T F : TensorField4) (x : Coordinate4)
 20045      (hg : (g x)ᵀ = g x) (hT : (T x)ᵀ = T x) (hF : (F x)ᵀ = F x) :
 20046      (correctedStress g T F x)ᵀ = correctedStress g T F x := by
 20047    simp only [correctedStress, Matrix.transpose_add, Matrix.transpose_smul, hT,
 20048      information_stress_symmetric g F x hg hF]
 20049  
 20050  theorem information_stress_smooth (U : Set Coordinate4) (g F : TensorField4)
 20051      (hg : SmoothMatrixOn U g) (hF : SmoothMatrixOn U F)
 20052      (hLor : ∀ x∈U, LorentzByCongruence (g x)) :
 20053      SmoothMatrixOn U (informationStress g F) := by
 20054    have hprod := SmoothMatrixOn.mul U (metricInverse g) F
 20055      (constructed_metric_inverse_smooth U g hg hLor) hF
 20056    have htrace : ContDiffOn ℝ ∞ (fun x => Matrix.trace (metricInverse g x * F x) / 2) U := by
 20057      have hsum : ContDiffOn ℝ ∞
 20058          (fun x => ∑ i : Fin 4, (metricInverse g x * F x) i i) U := by
 20059        apply ContDiffOn.sum
 20060        intro i _
 20061        exact hprod i i
 20062      exact hsum.div_const 2
 20063    intro i j
 20064    exact (hF i j).sub (htrace.mul (hg i j))
 20065  
 20066  theorem corrected_stress_differentiable (U : Set Coordinate4) (g T F : TensorField4)
 20067      (hg : SmoothMatrixOn U g) (hF : SmoothMatrixOn U F)
 20068      (hLor : ∀ x∈U, LorentzByCongruence (g x))
 20069      (hT : ∀ i j, DifferentiableOn ℝ (fun x => T x i j) U) :
 20070      ∀ i j, DifferentiableOn ℝ (fun x => correctedStress g T F x i j) U := by
 20071    intro i j
 20072    exact (hT i j).add
 20073      (((information_stress_smooth U g F hg hF hLor i j).differentiableOn (by simp)).const_mul (1/(2*Real.pi)))
 20074  
 20075  theorem metric_einstein_from_information_balance
 20076      (U : Set Coordinate4) (hU : IsOpen U) (hconn : IsPreconnected U)
 20077      (g T F : TensorField4)
 20078      (hg : SmoothMatrixOn U g) (hF : SmoothMatrixOn U F)
 20079      (hLor : ∀ x∈U, LorentzByCongruence (g x))
 20080      (hT : ∀ i j, DifferentiableOn ℝ (fun x => T x i j) U)
 20081      (hsT : ∀ x∈U, (T x)ᵀ = T x) (hsF : ∀ x∈U, (F x)ᵀ = F x)
 20082      (eta : ℝ) (heta : eta ≠ 0)
 20083      (hd : ∀ x∈U, ∀ j, tensorFieldDivergence (metricInverse g)
 20084        (leviCivitaField g (metricInverse g)) (correctedStress g T F) x j = 0)
 20085      (hb : ∀ x∈U, ∀ v, tensorQuad (g x) v = 0 →
 20086        eta * tensorQuad (coordinateRicci (leviCivitaField g (metricInverse g)) x) v =
 20087          2*Real.pi*tensorQuad (T x) v + tensorQuad (F x) v) :
 20088      ∃ cosmological : ℝ, ∀ x∈U,
 20089        geometricEinsteinTensor g (metricInverse g) (leviCivitaField g (metricInverse g)) x +
 20090          cosmological • g x = (2*Real.pi/eta) • correctedStress g T F x := by
 20091    apply metric_only_einstein_equation U hU hconn g (correctedStress g T F)
 20092      (2*Real.pi/eta) hLor hg (corrected_stress_differentiable U g T F hg hF hLor hT)
 20093      (fun x hx => corrected_stress_symmetric g T F x
 20094        (lorentz_metric_symmetric (g x) (hLor x hx)) (hsT x hx) (hsF x hx))
 20095    · intro x hx v hn
 20096      rw [tensorQuad_sub_smul, corrected_stress_null_contraction g T F x v hn]
 20097      have he := hb x hx v hn
 20098      apply (mul_left_cancel₀ heta)
 20099      field_simp [heta, Real.pi_ne_zero]
 20100      nlinarith only [he]
 20101    · exact hd
 20102  
 20103  theorem metric_einstein_from_microscopic_information
 20104      {ι : Type} [Fintype ι]
 20105      (U : Set Coordinate4) (hU : IsOpen U) (hconn : IsPreconnected U)
 20106      (g T F : TensorField4) (prob : Coordinate4 → ι → ℝ)
 20107      (hg : SmoothMatrixOn U g) (hF : SmoothMatrixOn U F)
 20108      (hLor : ∀ x∈U, LorentzByCongruence (g x))
 20109      (hT : ∀ i j, DifferentiableOn ℝ (fun x => T x i j) U)
 20110      (hsT : ∀ x∈U, (T x)ᵀ = T x) (hsF : ∀ x∈U, (F x)ᵀ = F x)
 20111      (hpos : ∀ x∈U, ∀ i, 0 < prob x i)
 20112      (screens : MetricScreenFamily U g)
 20113      (curves : ∀ x (_hx : x∈U) v (_hv : v ≠ 0) (_hn : tensorQuad (g x) v = 0),
 20114        DiagonalStateCurve (prob x))
 20115      (hFisher : ∀ x (hx : x∈U) v (hv : v ≠ 0) (hn : tensorQuad (g x) v = 0),
 20116        diagonalFisher (prob x) ((curves x hx v hv hn).tangent 0) = tensorQuad (F x) v)
 20117      (rate eta : ℝ) (hrate : rate ≠ 0) (heta : eta ≠ 0)
 20118      (hheat : ∀ x (hx : x∈U) v (hv : v ≠ 0) (hn : tensorQuad (g x) v = 0),
 20119        Tendsto (fun t => microscopicHeatError (curves x hx v hv hn) rate
 20120          (constructedHeat (screens x hx v hv hn) T rate hU hg hT) t / t^2)
 20121          (𝓝[<] 0) (𝓝 0))
 20122      (harea : ∀ x (hx : x∈U) v (hv : v ≠ 0) (hn : tensorQuad (g x) v = 0),
 20123        Tendsto (fun t => microscopicAreaError (curves x hx v hv hn) eta
 20124          (inducedArea g (screens x hx v hv hn).curve (screens x hx v hv hn).screen.vectors) t / t^2)
 20125          (𝓝[<] 0) (𝓝 0))
 20126      (hd : ∀ x∈U, ∀ j, tensorFieldDivergence (metricInverse g)
 20127        (leviCivitaField g (metricInverse g)) (correctedStress g T F) x j = 0) :
 20128      ∃ cosmological : ℝ, ∀ x∈U,
 20129        geometricEinsteinTensor g (metricInverse g) (leviCivitaField g (metricInverse g)) x +
 20130          cosmological • g x = (2*Real.pi/eta) • correctedStress g T F x := by
 20131    apply metric_einstein_from_information_balance U hU hconn g T F hg hF hLor hT hsT hsF eta heta hd
 20132    intro x hx v hn
 20133    by_cases hv : v = 0
 20134    · subst v
 20135      simp [tensorQuad]
 20136    · have hG := levi_civita_field_smooth U hU g (metricInverse g) hg
 20137        (constructed_metric_inverse_smooth U g hg hLor)
 20138      have ht := levi_civita_field_torsion_free U hU g (metricInverse g)
 20139        (fun y hy => lorentz_metric_symmetric (g y) (hLor y hy))
 20140      have he := geometric_microscopic_compatibility (curves x hx v hv hn) U hU g
 20141        (leviCivitaField g (metricInverse g)) T hg hG hT x v
 20142        (screens x hx v hv hn) (ht x hx) (hpos x hx) rate eta hrate
 20143        (hheat x hx v hv hn) (harea x hx v hv hn)
 20144      simpa only [hFisher x hx v hv hn] using he
 20145  
 20146  theorem zero_information_recovers_original_source (g T : TensorField4) :
 20147      correctedStress g T (fun _ => 0) = T := by
 20148    funext x
 20149    simp [correctedStress, informationStress]
 20150  
 20151  #print axioms informationStress
 20152  #print axioms correctedStress
 20153  #print axioms tensor_quad_add
 20154  #print axioms tensor_quad_smul
 20155  #print axioms information_stress_null_contraction
 20156  #print axioms corrected_stress_null_contraction
 20157  #print axioms information_stress_symmetric
 20158  #print axioms corrected_stress_symmetric
 20159  #print axioms information_stress_smooth
 20160  #print axioms corrected_stress_differentiable
 20161  #print axioms metric_einstein_from_information_balance
 20162  #print axioms metric_einstein_from_microscopic_information
 20163  #print axioms zero_information_recovers_original_source
 20164  
 20165  end
 20166  end ChatgptAudit.FisherEinstein
 20167  ''',
 20168      "TGLExt/UnitarySourceCalibration.lean":
 20169  r'''-- ---------------------------------------------------------------------
 20170  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 20171  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 20172  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 20173  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 20174  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 20175  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 20176  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 20177  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 20178  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 20179  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 20180  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 20181  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 20182  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 20183  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 20184  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 20185  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 20186  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 20187  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 20188  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 20189  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 20190  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 20191  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 20192  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 20193  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 20194  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 20195  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 20196  -- ---------------------------------------------------------------------
 20197  import TGLExt.SignedCovectorCoverage
 20198  
 20199  set_option autoImplicit false
 20200  set_option maxHeartbeats 3500000
 20201  namespace ChatgptAudit.UnitaryCalibration
 20202  open Matrix Set TGLExt ChatgptAudit.GeneralMetric ChatgptAudit.Coherent023
 20203    ChatgptAudit.Unitary022 ChatgptAudit.SignedCoverage
 20204  open scoped ContDiff
 20205  noncomputable section
 20206  
 20207  def positiveCoupling : ℝ := coherentCoupling (-3/5) (4/5) (3/5) (4/5)
 20208  def negativeCoupling : ℝ := coherentCoupling 0 1 (3/5) (4/5)
 20209  
 20210  theorem positive_coupling_positive : 0<positiveCoupling :=
 20211    coherent_negative_control_coupling_positive
 20212  
 20213  theorem negative_coupling_negative : negativeCoupling<0 := by
 20214    unfold negativeCoupling coherentCoupling
 20215    exact div_neg_of_neg_of_pos (neg_neg_of_pos positive_control_response_strict) Real.pi_pos
 20216  
 20217  def positiveScale : ℝ := Real.sqrt (8/positiveCoupling)
 20218  def negativeScale : ℝ := Real.sqrt (8/(-negativeCoupling))
 20219  
 20220  theorem positive_scale_squared : positiveScale^2=8/positiveCoupling := by
 20221    exact Real.sq_sqrt (div_nonneg (by norm_num) (le_of_lt positive_coupling_positive))
 20222  
 20223  theorem negative_scale_squared : negativeScale^2=8/(-negativeCoupling) := by
 20224    exact Real.sq_sqrt (div_nonneg (by norm_num) (le_of_lt (neg_pos.mpr negative_coupling_negative)))
 20225  
 20226  theorem positive_scale_identity : positiveCoupling*positiveScale^2=8 := by
 20227    rw [positive_scale_squared]
 20228    field_simp [ne_of_gt positive_coupling_positive]
 20229  
 20230  theorem negative_scale_identity : negativeCoupling*negativeScale^2= -8 := by
 20231    rw [negative_scale_squared]
 20232    field_simp [ne_of_lt negative_coupling_negative]
 20233  
 20234  theorem covector_stress_vector_smul (g gi : Tensor4) (w : Coordinate4) (r c : ℝ) :
 20235      covectorStress g gi (r • w) c = covectorStress g gi w (c*r^2) := by
 20236    ext i j
 20237    simp only [covectorStress, Matrix.smul_apply, Matrix.sub_apply, Matrix.vecMulVec,
 20238      Matrix.of_apply, Pi.smul_apply, smul_eq_mul, tensorQuad, Matrix.mulVec, dotProduct,
 20239      Fin.sum_univ_four]
 20240    ring
 20241  
 20242  theorem weighted_scaled_stress (g gi : Tensor4) (w : Coordinate4) (r c weight : ℝ) :
 20243      weight • covectorStress g gi (r • w) c =
 20244        covectorStress g gi w (weight*(c*r^2)) := by
 20245    rw [covector_stress_vector_smul]
 20246    simp only [covectorStress, smul_smul]
 20247  
 20248  theorem positive_calibration (g gi : Tensor4) (w : Coordinate4) :
 20249      ((1:ℝ)/8) • covectorStress g gi (positiveScale • w) positiveCoupling =
 20250        covectorStress g gi w 1 := by
 20251    rw [weighted_scaled_stress, positive_scale_identity]
 20252    norm_num
 20253  
 20254  theorem negative_calibration (g gi : Tensor4) (w : Coordinate4) :
 20255      ((1:ℝ)/8) • covectorStress g gi (negativeScale • w) negativeCoupling =
 20256        covectorStress g gi w (-1) := by
 20257    rw [weighted_scaled_stress, negative_scale_identity]
 20258    norm_num
 20259  
 20260  abbrev CalibrationIndex := Fin 4 × Fin 2
 20261  
 20262  def calibrationAxisA (j : CalibrationIndex) : ℝ :=
 20263    if j.2=0 then -3/5 else 0
 20264  
 20265  def calibrationAxisB (j : CalibrationIndex) : ℝ :=
 20266    if j.2=0 then 4/5 else 1
 20267  
 20268  def calibrationCovector (A : Tensor4) (j : CalibrationIndex) : Coordinate4 :=
 20269    if j.2=0 then positiveScale • plusCovector A j.1
 20270    else negativeScale • minusCovector A j.1
 20271  
 20272  def calibratedStress (g gi A : Tensor4) : Tensor4 :=
 20273    ∑ j : CalibrationIndex, ((1:ℝ)/8) • covectorStress g gi (calibrationCovector A j)
 20274      (coherentCoupling (calibrationAxisA j) (calibrationAxisB j) (3/5) (4/5))
 20275  
 20276  theorem calibration_axes_normalized (j : CalibrationIndex) :
 20277      (calibrationAxisA j)^2+(calibrationAxisB j)^2=1 := by
 20278    unfold calibrationAxisA calibrationAxisB
 20279    split_ifs <;> norm_num
 20280  
 20281  theorem calibration_weights_positive : ∀ _j : CalibrationIndex, (0:ℝ)<1/8 := by
 20282    intro _
 20283    norm_num
 20284  
 20285  theorem calibration_weights_normalized : (∑ _j : CalibrationIndex, (1:ℝ)/8)=1 := by
 20286    norm_num
 20287  
 20288  theorem calibrated_stress_is_signed_stress (g gi A : Tensor4) :
 20289      calibratedStress g gi A=signedStress g gi A := by
 20290    unfold calibratedStress
 20291    rw [Fintype.sum_prod_type]
 20292    simp only [Fin.sum_univ_two, calibrationAxisA, calibrationAxisB, calibrationCovector]
 20293    norm_num only
 20294    have h10 : (1 : Fin 2) ≠ 0 := by decide
 20295    simp only [if_true, h10, if_false]
 20296    simp only [← neg_div]
 20297    change (∑ i : Fin 4,
 20298      (((1:ℝ)/8) • covectorStress g gi (positiveScale • plusCovector A i) positiveCoupling +
 20299      ((1:ℝ)/8) • covectorStress g gi (negativeScale • minusCovector A i) negativeCoupling))=_
 20300    simp only [positive_calibration, negative_calibration]
 20301    rfl
 20302  
 20303  theorem every_symmetric_source_has_unitary_calibration (g gi T : Tensor4)
 20304      (hi : gi*g=1) (hg : gᵀ=g) (hT : Tᵀ=T) :
 20305      calibratedStress g gi (traceReverse g gi T)=T := by
 20306    rw [calibrated_stress_is_signed_stress,
 20307      every_symmetric_source_has_eight_covectors g gi T hi hg hT]
 20308  
 20309  theorem calibration_covector_smooth (U : Set Coordinate4) (A : TensorField4)
 20310      (hA : SmoothMatrixOn U A) (j : CalibrationIndex) :
 20311      SmoothVectorOn U (fun x => calibrationCovector (A x) j) := by
 20312    intro k
 20313    unfold calibrationCovector
 20314    split_ifs
 20315    · exact contDiffOn_const.mul (plus_covector_smooth U A hA j.1 k)
 20316    · exact contDiffOn_const.mul (minus_covector_smooth U A hA j.1 k)
 20317  
 20318  theorem general_source_unitary_covectors_smooth
 20319      (U : Set Coordinate4) (g T : TensorField4)
 20320      (hg : SmoothMatrixOn U g) (hT : SmoothMatrixOn U T)
 20321      (hLor : ∀ x∈U, LorentzByCongruence (g x)) (j : CalibrationIndex) :
````
