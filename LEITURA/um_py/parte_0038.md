<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 38 de 542 · reading edition, part 38 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 46.544 a 47.929 do um.py; bytes [2716070, 2786279) da fonte (o original exato desta faixa: `curl -L -r 2716070-2786278 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0037.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0039.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0038.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 46544      ← Complex.ofReal_sum, siteW_sum, Complex.ofReal_one] using h
 46545  
 46546  /-- An added product-state site disappears from the filtered sandwich under its weighted trace. -/
 46547  theorem weighted_slice_relative_filter_step (P Q : SiteProfile) (N : ℕ)
 46548      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 46549      weightedStepSlice P N
 46550        (relativeFilter (towerW P (N+1)) (towerW Q (N+1)) *
 46551          towerStep a *
 46552          relativeFilter (towerW P (N+1)) (towerW Q (N+1))) =
 46553        relativeFilter (towerW P N) (towerW Q N) * a *
 46554          relativeFilter (towerW P N) (towerW Q N) := by
 46555    have hfilter :
 46556        relativeFilter (towerW P (N+1)) (towerW Q (N+1)) =
 46557          relativeFilter (towerW P N) (towerW Q N) ⊗ₖ
 46558            relativeFilter (siteW (P.w (N+1))) (siteW (Q.w (N+1))) :=
 46559      ChatgptAudit.Profile026.profile_filter_step P Q N
 46560    simp only [hfilter, towerStep, ← Matrix.mul_kronecker_mul, mul_one]
 46561    rw [weighted_slice_kronecker, site_relative_filter_square_normalized, one_smul]
 46562  
 46563  /-- Exact finite-prefix reduction for an arbitrary, possibly non-Hermitian, local matrix. -/
 46564  theorem finite_filter_local_reduction (P Q : SiteProfile) (N : ℕ)
 46565      (X : Matrix (Fin 2) (Fin 2) ℂ) :
 46566      towerExpectation P 0
 46567        (towerPi P (N := N)
 46568          (relativeFilter (towerW P N) (towerW Q N) *
 46569            tPush (Nat.zero_le N) X *
 46570            relativeFilter (towerW P N) (towerW Q N))) =
 46571        towerPi P (N := 0)
 46572          (relativeFilter (towerW P 0) (towerW Q 0) * X *
 46573            relativeFilter (towerW P 0) (towerW Q 0)) := by
 46574    induction N with
 46575    | zero =>
 46576        simpa only [tPush_self] using
 46577          (expectation_fixes (P := P) 0
 46578            (relativeFilter (towerW P 0) (towerW Q 0) * X *
 46579              relativeFilter (towerW P 0) (towerW Q 0)))
 46580    | succ N ih =>
 46581        rw [tPush_succ (Nat.zero_le N) (Nat.zero_le (N+1))]
 46582        calc
 46583          towerExpectation P 0
 46584              (towerPi P (N := N+1)
 46585                (relativeFilter (towerW P (N+1)) (towerW Q (N+1)) *
 46586                  towerStep (tPush (Nat.zero_le N) X) *
 46587                  relativeFilter (towerW P (N+1)) (towerW Q (N+1)))) =
 46588              towerExpectation P 0
 46589                (towerExpectation P N
 46590                  (towerPi P (N := N+1)
 46591                    (relativeFilter (towerW P (N+1)) (towerW Q (N+1)) *
 46592                      towerStep (tPush (Nat.zero_le N) X) *
 46593                      relativeFilter (towerW P (N+1)) (towerW Q (N+1))))) := by
 46594              rw [expectation_tower, min_eq_left (Nat.zero_le N)]
 46595          _ = towerExpectation P 0
 46596                (towerPi P (N := N)
 46597                  (relativeFilter (towerW P N) (towerW Q N) *
 46598                    tPush (Nat.zero_le N) X *
 46599                    relativeFilter (towerW P N) (towerW Q N))) := by
 46600              rw [expectation_step_slice, weighted_slice_relative_filter_step]
 46601          _ = _ := ih
 46602  
 46603  /-- The same finite reduction stated directly for products of represented operators. -/
 46604  theorem finite_filter_operator_local_reduction (P Q : SiteProfile) (N : ℕ)
 46605      (X : Matrix (Fin 2) (Fin 2) ℂ) :
 46606      towerExpectation P 0
 46607        (towerPi P (N := N) (relativeFilter (towerW P N) (towerW Q N)) *
 46608          towerPi P (N := 0) X *
 46609          towerPi P (N := N) (relativeFilter (towerW P N) (towerW Q N))) =
 46610        towerPi P (N := 0)
 46611          (relativeFilter (towerW P 0) (towerW Q 0) * X *
 46612            relativeFilter (towerW P 0) (towerW Q 0)) := by
 46613    simpa only [towerPi_mul, towerPi_compat] using
 46614      finite_filter_local_reduction P Q N X
 46615  
 46616  /-- The state-normalized local filter, with exactly the weights of the global likelihood family. -/
 46617  def localStateFilter (b : SummableAmplitude) (t : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
 46618    relativeFilter (towerW thirdThermalReference 0) (towerW (amplitudeProfile b t) 0)
 46619  
 46620  theorem local_state_filter_weights (b : SummableAmplitude) (t : ℝ) :
 46621      localStateFilter b t =
 46622        relativeFilter (siteW (1/3)) (siteW (1/3 - b.value 0 * regularParameter t)) := rfl
 46623  
 46624  /-- Reduction of the actual norm-limit likelihood filter to the entire local matrix algebra. -/
 46625  theorem global_filter_local_reduction (b : SummableAmplitude) (t : ℝ)
 46626      (X : Matrix (Fin 2) (Fin 2) ℂ) :
 46627      towerExpectation thirdThermalReference 0
 46628        (likelihoodFilter b t * towerPi thirdThermalReference (N := 0) X * likelihoodFilter b t) =
 46629        towerPi thirdThermalReference (N := 0) (localStateFilter b t * X * localStateFilter b t) := by
 46630    have hR : Tendsto
 46631        (fun N : ℕ => towerPi thirdThermalReference (N := N)
 46632          (relativeFilter (towerW thirdThermalReference N) (towerW (amplitudeProfile b t) N)))
 46633        atTop (𝓝 (likelihoodFilter b t)) := by
 46634      simpa only [likelihood_prefix_filter] using likelihood_filter_prefix_limit b t
 46635    have hprod : Tendsto
 46636        (fun N : ℕ =>
 46637          towerPi thirdThermalReference (N := N)
 46638            (relativeFilter (towerW thirdThermalReference N) (towerW (amplitudeProfile b t) N)) *
 46639          towerPi thirdThermalReference (N := 0) X *
 46640          towerPi thirdThermalReference (N := N)
 46641            (relativeFilter (towerW thirdThermalReference N) (towerW (amplitudeProfile b t) N)))
 46642        atTop
 46643        (𝓝 (likelihoodFilter b t * towerPi thirdThermalReference (N := 0) X * likelihoodFilter b t)) :=
 46644      (hR.mul tendsto_const_nhds).mul hR
 46645    have he : Tendsto
 46646        (fun N : ℕ => towerExpectation thirdThermalReference 0
 46647          (towerPi thirdThermalReference (N := N)
 46648              (relativeFilter (towerW thirdThermalReference N) (towerW (amplitudeProfile b t) N)) *
 46649            towerPi thirdThermalReference (N := 0) X *
 46650            towerPi thirdThermalReference (N := N)
 46651              (relativeFilter (towerW thirdThermalReference N) (towerW (amplitudeProfile b t) N))))
 46652        atTop
 46653        (𝓝 (towerExpectation thirdThermalReference 0
 46654          (likelihoodFilter b t * towerPi thirdThermalReference (N := 0) X * likelihoodFilter b t))) :=
 46655      (expectationCLM thirdThermalReference 0).continuous.continuousAt.tendsto.comp hprod
 46656    have hconstant : Tendsto
 46657        (fun _N : ℕ => towerPi thirdThermalReference (N := 0)
 46658          (localStateFilter b t * X * localStateFilter b t))
 46659        atTop
 46660        (𝓝 (towerExpectation thirdThermalReference 0
 46661          (likelihoodFilter b t * towerPi thirdThermalReference (N := 0) X * likelihoodFilter b t))) := by
 46662      simpa only [finite_filter_operator_local_reduction, localStateFilter] using he
 46663    exact tendsto_nhds_unique hconstant tendsto_const_nhds
 46664  
 46665  /-- Decoding the conditional expectation gives a literal equality of two-by-two matrices. -/
 46666  theorem global_filter_local_matrix (b : SummableAmplitude) (t : ℝ)
 46667      (X : Matrix (Fin 2) (Fin 2) ℂ) :
 46668      expectationMatrix thirdThermalReference 0
 46669        (likelihoodFilter b t * towerPi thirdThermalReference (N := 0) X * likelihoodFilter b t) =
 46670        localStateFilter b t * X * localStateFilter b t := by
 46671    apply towerPi_injective thirdThermalReference 0
 46672    change towerExpectation thirdThermalReference 0
 46673        (likelihoodFilter b t * towerPi thirdThermalReference (N := 0) X * likelihoodFilter b t) =
 46674      towerPi thirdThermalReference (N := 0) (localStateFilter b t * X * localStateFilter b t)
 46675    exact global_filter_local_reduction b t X
 46676  
 46677  /-- On the local GNS subspace, compression of the filtered operator is this represented matrix. -/
 46678  theorem global_filter_local_compression (b : SummableAmplitude) (t : ℝ)
 46679      (X : Matrix (Fin 2) (Fin 2) ℂ) {v : TowerHilbert thirdThermalReference}
 46680      (hv : v ∈ levelSpace thirdThermalReference 0) :
 46681      levelProject thirdThermalReference 0
 46682        ((likelihoodFilter b t * towerPi thirdThermalReference (N := 0) X * likelihoodFilter b t) v) =
 46683        towerPi thirdThermalReference (N := 0) (localStateFilter b t * X * localStateFilter b t) v := by
 46684    have hA : likelihoodFilter b t * towerPi thirdThermalReference (N := 0) X * likelihoodFilter b t ∈
 46685        theFactorObject thirdThermalReference :=
 46686      (theFactorObject thirdThermalReference).mul_mem
 46687        ((theFactorObject thirdThermalReference).mul_mem
 46688          (likelihood_filter_mem_factor b t) (towerPi_mem_factor (P := thirdThermalReference) (N := 0) X))
 46689        (likelihood_filter_mem_factor b t)
 46690    have hc := expectation_compression (P := thirdThermalReference) 0
 46691      (likelihoodFilter b t * towerPi thirdThermalReference (N := 0) X * likelihoodFilter b t) hA hv
 46692    rw [global_filter_local_reduction] at hc
 46693    exact hc.symm
 46694  
 46695  /-- The boost of the local Hermitian block comes from the actual global filter,
 46696      after the explicit determinant-normalizing scalar is applied to its conditional expectation. -/
 46697  theorem global_filter_local_boost (b : SummableAmplitude) (t tau x y z : ℝ) :
 46698      let q := (amplitudeProfile b t).w 0
 46699      let ell0 := Real.log q - Real.log (1/3)
 46700      let ell1 := Real.log (1-q) - Real.log (1-(1/3))
 46701      let c := Real.exp (-(ell0+ell1)/4)
 46702      let chi := (ell0-ell1)/2
 46703      (c : ℂ)^2 • towerExpectation thirdThermalReference 0
 46704        (likelihoodFilter b t *
 46705          towerPi thirdThermalReference (N := 0) (hermitianMatrix tau x y z) *
 46706          likelihoodFilter b t) =
 46707        towerPi thirdThermalReference (N := 0)
 46708          (hermitianMatrix
 46709            (Real.cosh chi*tau + Real.sinh chi*z) x y
 46710            (Real.sinh chi*tau + Real.cosh chi*z)) := by
 46711    let q := (amplitudeProfile b t).w 0
 46712    let ell0 := Real.log q - Real.log (1/3)
 46713    let ell1 := Real.log (1-q) - Real.log (1-(1/3))
 46714    let c := Real.exp (-(ell0+ell1)/4)
 46715    let chi := (ell0-ell1)/2
 46716    change (c : ℂ)^2 • towerExpectation thirdThermalReference 0
 46717        (likelihoodFilter b t *
 46718          towerPi thirdThermalReference (N := 0) (hermitianMatrix tau x y z) *
 46719          likelihoodFilter b t) =
 46720      towerPi thirdThermalReference (N := 0)
 46721        (hermitianMatrix
 46722          (Real.cosh chi*tau + Real.sinh chi*z) x y
 46723          (Real.sinh chi*tau + Real.cosh chi*z))
 46724    have hfilter : normalizedLocalFilter ell0 ell1 =
 46725        (c : ℂ) • localStateFilter b t := by
 46726      exact normalized_local_filter_from_relative (1/3) q
 46727        (by norm_num) (by norm_num)
 46728        ((amplitudeProfile b t).pos 0) ((amplitudeProfile b t).lt_one 0)
 46729    have hr : (localStateFilter b t)ᴴ = localStateFilter b t :=
 46730      relative_filter_self_adjoint _ _
 46731    have hscaled :
 46732        (c : ℂ)^2 •
 46733          (localStateFilter b t * hermitianMatrix tau x y z * localStateFilter b t) =
 46734        hermitianMatrix
 46735          (Real.cosh chi*tau + Real.sinh chi*z) x y
 46736          (Real.sinh chi*tau + Real.cosh chi*z) := by
 46737      simpa only [hfilter, Matrix.conjTranspose_smul, Complex.star_def,
 46738        Complex.conj_ofReal, hr, smul_mul_assoc, mul_smul_comm, smul_smul, pow_two]
 46739        using normalized_local_filter_boost ell0 ell1 tau x y z
 46740    calc
 46741      (c : ℂ)^2 • towerExpectation thirdThermalReference 0
 46742          (likelihoodFilter b t *
 46743            towerPi thirdThermalReference (N := 0) (hermitianMatrix tau x y z) *
 46744            likelihoodFilter b t) =
 46745          (c : ℂ)^2 • towerPi thirdThermalReference (N := 0)
 46746            (localStateFilter b t * hermitianMatrix tau x y z * localStateFilter b t) := by
 46747          rw [global_filter_local_reduction]
 46748      _ = towerPi thirdThermalReference (N := 0)
 46749            ((c : ℂ)^2 •
 46750              (localStateFilter b t * hermitianMatrix tau x y z * localStateFilter b t)) :=
 46751          (towerPi_smul (P := thirdThermalReference) (N := 0) ((c : ℂ)^2) _).symm
 46752      _ = _ := congrArg (fun A : Matrix (Fin 2) (Fin 2) ℂ => towerPi thirdThermalReference (N := 0) A)
 46753        hscaled
 46754  
 46755  #print axioms weighted_slice_kronecker
 46756  #print axioms site_relative_filter_square_normalized
 46757  #print axioms weighted_slice_relative_filter_step
 46758  #print axioms finite_filter_local_reduction
 46759  #print axioms finite_filter_operator_local_reduction
 46760  #print axioms localStateFilter
 46761  #print axioms local_state_filter_weights
 46762  #print axioms global_filter_local_reduction
 46763  #print axioms global_filter_local_matrix
 46764  #print axioms global_filter_local_compression
 46765  #print axioms global_filter_local_boost
 46766  
 46767  end
 46768  end ChatgptAudit.Cone039
 46769  ''',
 46770      "TGLExt/RelativeEntropyClock.lean":
 46771  r'''-- ---------------------------------------------------------------------
 46772  -- PEDRA DA BANCADA CHATGPT — ENTREGA_040 (06/09/2026), transposta em 06/09/2026
 46773  -- Lote 039..041 (ORDEM_008 cumprida: zero instancias anonimas; lote compilado junto em diretorio limpo).
 46774  --   039: CONE LOCAL E FILTRO — coordenadas de Herm2, produtos externos positivos singulares, rigidez
 46775  --   quadratica condicional, filtro e fase dos logaritmos locais (fatores, sinais, det, nao unitalidade),
 46776  --   reducao global ao bloco 0 (igualdade de operadores, compressao GNS). NAO pago: Delta^(it) como boost
 46777  --   sobre a tetrade (a obstrucao finita anterior segue). 040 (resposta a ORDEM_009): OBSTRUCAO PRECISA —
 46778  --   o fluxo modular do estado fixo nao percorre a curva de estados; o relogio de Fisher (lambda_F = 1/2 - 3k/16)
 46779  --   e toda inversa normalizada do relogio entropico (lambda_D = 1/2 - k/8) FALHAM no casamento quartico da
 46780  --   familia de um sitio (excedem lambda* = 1/2 - 9B2/(8 log2 B) - eta O/(2 log2 B)) embora preservem o
 46781  --   quadratico; o relogio afim da lambda = 0; a rede A(I) <= A(J) sse I <= J com representacao local fiel;
 46782  --   NEGATIVO: a area NAO e escalar so da algebra e do estado (dois protocolos de tangentes, duas densidades).
 46783  --   H3 (habitante) segue OPEN — o tipo canonico foi usado para PROVAR o negativo. 041: FLUXO DE CALOR efetivo
 46784  --   Q(t) = int_0^t -kappa u m A(u) du ligado por teorema a metrica/geodesica/waveMatter/Jacobi; a igualdade
 46785  --   FINITA exata Q = kappa eta (A-1)/(2 pi) FALHA (C/t^4 -> kappa eta (a^2+c^2)/(24 pi) > 0); a relacao
 46786  --   infinitesimal segue compativel. Estatuto [REAL / DERIVED / INPUT / OPEN]: familia especificada; area
 46787  --   fisica, EquilibriumScreenData compativel, materia/geometria/normalizacao e reconstrucao geral OPEN.
 46788  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 16/16, 18/18, 8/8; 3/3 auditores exit 0;
 46789  --   recompilacao INDEPENDENTE 11/11, axiomas no trio; guarda de colisao; enunciados lidos.
 46790  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito: zero anonimas).
 46791  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 46792  -- ---------------------------------------------------------------------
 46793  import TGLExt.BinaryRelativeQuartic
 46794  import Mathlib.Analysis.Calculus.LHopital
 46795  set_option autoImplicit false
 46796  set_option maxHeartbeats 2500000
 46797  namespace ChatgptAudit.Clock040
 46798  open Filter Set TGLExt ChatgptAudit.Micro021 ChatgptAudit.Response028
 46799    ChatgptAudit.Quartic037 ChatgptAudit.Flow020
 46800  open scoped Topology
 46801  noncomputable section
 46802  
 46803  /-- A cubic primitive limit from an actual derivative on the negative half-neighbourhood. -/
 46804  theorem primitive_cubic_limit (flux primitive : ℝ → ℝ) (coefficient : ℝ)
 46805      (hderiv : ∀ᶠ t in 𝓝[<] (0:ℝ), HasDerivAt primitive (flux t) t)
 46806      (hcontinuous : ContinuousAt primitive 0) (hzero : primitive 0 = 0)
 46807      (hflux : Tendsto (fun t => flux t / t^2) (𝓝[<] 0) (𝓝 coefficient)) :
 46808      Tendsto (fun t => primitive t / t^3) (𝓝[<] 0) (𝓝 (coefficient / 3)) := by
 46809    have hg : ∀ᶠ t in 𝓝[<] (0:ℝ),
 46810        HasDerivAt (fun s : ℝ => s^3) (3*t^2) t :=
 46811      Filter.Eventually.of_forall (fun t => by
 46812        have h := (hasDerivAt_id t).pow 3
 46813        have he : (id ^ 3 : ℝ → ℝ) = (fun s : ℝ => s^3) := by funext s; rfl
 46814        rw [he] at h
 46815        simpa using h)
 46816    have hgn : ∀ᶠ t in 𝓝[<] (0:ℝ), 3*t^2 ≠ 0 := by
 46817      filter_upwards [self_mem_nhdsWithin] with t ht
 46818      exact mul_ne_zero (by norm_num) (pow_ne_zero _ (ne_of_lt ht))
 46819    have hfzero : Tendsto primitive (𝓝[<] 0) (𝓝 0) := by
 46820      simpa only [hzero] using hcontinuous.tendsto.mono_left nhdsWithin_le_nhds
 46821    have hgzero : Tendsto (fun t : ℝ => t^3) (𝓝[<] 0) (𝓝 0) := by
 46822      simpa using ((continuousAt_id : ContinuousAt (fun t : ℝ => t) 0).pow 3).tendsto.mono_left nhdsWithin_le_nhds
 46823    have hratio : Tendsto (fun t => flux t/(3*t^2)) (𝓝[<] 0) (𝓝 (coefficient/3)) := by
 46824      simpa only [mul_comm (3:ℝ), div_mul_eq_div_div] using hflux.div_const (3:ℝ)
 46825    exact HasDerivAt.lhopital_zero_nhdsLT hderiv hg hgn hfzero hgzero hratio
 46826  
 46827  def binaryEntropySlope (k y : ℝ) : ℝ :=
 46828    k*(Real.log (1/3+k*y)-Real.log (1/3)) -
 46829      k*(Real.log (1-(1/3+k*y))-Real.log (1-(1/3)))
 46830  
 46831  def binaryEntropyCurvature (k y : ℝ) : ℝ :=
 46832    k^2/(1/3+k*y)+k^2/(1-(1/3+k*y))
 46833  
 46834  theorem binary_entropy_slope_zero (k : ℝ) : binaryEntropySlope k 0 = 0 := by
 46835    simp [binaryEntropySlope]
 46836  
 46837  theorem binary_entropy_curvature_zero (k : ℝ) :
 46838      binaryEntropyCurvature k 0 = (9/2)*k^2 := by
 46839    norm_num [binaryEntropyCurvature]; ring
 46840  
 46841  theorem binary_entropy_curvature_derivative_zero (k : ℝ) :
 46842      HasDerivAt (binaryEntropyCurvature k) (-(27/4)*k^3) 0 := by
 46843    have hp := ((hasDerivAt_id (0:ℝ)).const_mul k).const_add (1/3:ℝ)
 46844    have hq := hp.const_sub 1
 46845    have h := ((hasDerivAt_const (0:ℝ) (k^2)).div hp (by norm_num)).add
 46846      ((hasDerivAt_const (0:ℝ) (k^2)).div hq (by norm_num))
 46847    convert h using 1
 46848    all_goals first | rfl | (norm_num; ring)
 46849  
 46850  theorem binary_entropy_positive_near (k : ℝ) :
 46851      ∀ᶠ y in 𝓝 (0:ℝ), 0 < 1/3+k*y ∧ 0 < 1-(1/3+k*y) := by
 46852    have hp := ((hasDerivAt_id (0:ℝ)).const_mul k).const_add (1/3:ℝ)
 46853    have hq := hp.const_sub 1
 46854    have ha := hp.continuousAt.eventually (Ioi_mem_nhds (by norm_num : (0:ℝ)<1/3+k*0))
 46855    have hb := hq.continuousAt.eventually (Ioi_mem_nhds (by norm_num : (0:ℝ)<1-(1/3+k*0)))
 46856    exact ha.and hb
 46857  
 46858  theorem binary_entropy_slope_derivative (k y : ℝ)
 46859      (hp : 1/3+k*y ≠ 0) (hq : 1-(1/3+k*y) ≠ 0) :
 46860      HasDerivAt (binaryEntropySlope k) (binaryEntropyCurvature k y) y := by
 46861    have ha := ((hasDerivAt_id y).const_mul k).const_add (1/3:ℝ)
 46862    have hb := ha.const_sub 1
 46863    have h := (((ha.log hp).sub_const (Real.log (1/3))).const_mul k).sub
 46864      (((hb.log hq).sub_const (Real.log (1-(1/3)))).const_mul k)
 46865    convert h using 1 <;> first | rfl | dsimp [binaryEntropyCurvature]; ring
 46866  
 46867  theorem binary_entropy_actual_derivative (k : ℝ) :
 46868      ∀ᶠ y in 𝓝[<] (0:ℝ),
 46869        HasDerivAt
 46870          (fun z => diagonalRelativeEntropy (siteW (1/3+k*z)) (siteW (1/3)))
 46871          (binaryEntropySlope k y) y := by
 46872    have h := relative_curve_derivative_past (binaryAffineCurve k)
 46873      (siteW_pos (by norm_num) (by norm_num))
 46874    filter_upwards [h] with y hy
 46875    convert hy using 1
 46876    · rfl
 46877    · simp [relativeEntropyRate, binaryAffineCurve, binaryEntropySlope, siteW,
 46878        Fin.sum_univ_two]
 46879      ring
 46880  
 46881  theorem binary_entropy_slope_quadratic_limit (k : ℝ) :
 46882      Tendsto (fun y => (binaryEntropySlope k y-(9/2)*k^2*y)/y^2)
 46883        (𝓝[<] 0) (𝓝 (-(27/8)*k^3)) := by
 46884    have hc := binary_entropy_curvature_derivative_zero k
 46885    have hs : Tendsto (fun y => (binaryEntropyCurvature k y-(9/2)*k^2)/y)
 46886        (𝓝[<] 0) (𝓝 (-(27/4)*k^3)) := by
 46887      simpa only [zero_add, binary_entropy_curvature_zero, sub_zero,
 46888        smul_eq_mul, div_eq_mul_inv, mul_comm] using hc.tendsto_slope_zero_left
 46889    have h := primitive_quadratic_limit
 46890      (fun y => binaryEntropyCurvature k y-(9/2)*k^2)
 46891      (fun y => binaryEntropySlope k y-(9/2)*k^2*y) (-(27/4)*k^3) ?_ ?_ ?_ hs
 46892    · convert h using 1
 46893      ring
 46894    · filter_upwards [(binary_entropy_positive_near k).filter_mono nhdsWithin_le_nhds] with y hy
 46895      convert (binary_entropy_slope_derivative k y (ne_of_gt hy.1) (ne_of_gt hy.2)).sub
 46896        ((hasDerivAt_id y).const_mul ((9/2)*k^2)) using 1
 46897      all_goals first | rfl | simp only [mul_one]
 46898    · exact ((binary_entropy_slope_derivative k 0 (by norm_num) (by norm_num)).continuousAt).sub
 46899        (continuousAt_const.mul continuousAt_id)
 46900    · simp [binary_entropy_slope_zero]
 46901  
 46902  theorem binary_entropy_cubic_limit (k : ℝ) :
 46903      Tendsto (fun y => (diagonalRelativeEntropy (siteW (1/3+k*y)) (siteW (1/3)) -
 46904          (9/4)*k^2*y^2)/y^3)
 46905        (𝓝[<] 0) (𝓝 (-(9/8)*k^3)) := by
 46906    have h := primitive_cubic_limit
 46907      (fun y => binaryEntropySlope k y-(9/2)*k^2*y)
 46908      (fun y => diagonalRelativeEntropy (siteW (1/3+k*y)) (siteW (1/3)) -
 46909        (9/4)*k^2*y^2) (-(27/8)*k^3) ?_ ?_ ?_
 46910      (binary_entropy_slope_quadratic_limit k)
 46911    · convert h using 1
 46912      ring
 46913    · filter_upwards [binary_entropy_actual_derivative k] with y hy
 46914      have hd := ((hasDerivAt_id y).pow 2).const_mul ((9/4)*k^2)
 46915      simp only [id_eq] at hd
 46916      convert hy.sub hd using 1 <;> first | rfl | ring
 46917    · exact (relative_curve_continuous_zero (binaryAffineCurve k)
 46918        (siteW_pos (by norm_num) (by norm_num))).sub
 46919          (continuousAt_const.mul (continuousAt_id.pow 2))
 46920    · simp only [mul_zero, add_zero, relative_entropy_self, zero_pow (by norm_num : 2 ≠ 0), sub_zero]
 46921  
 46922  theorem regular_parameter_square_sixth_limit :
 46923      Tendsto (fun t : ℝ => (regularParameter t ^ 2 - t^4)/t^6)
 46924        (𝓝[≠] 0) (𝓝 (-2)) := by
 46925    have ht := quartic_time_tendsto_zero
 46926    have h := ((ht.pow 2).const_add 2).neg.div (((ht.pow 2).const_add 1).pow 2) (by norm_num)
 46927    norm_num at h
 46928    apply h.congr'
 46929    filter_upwards [quartic_punctured_time_nonzero] with t ht0
 46930    dsimp [regularParameter]
 46931    field_simp [ht0]
 46932    ring
 46933  
 46934  /-- Sixth order of the actual existing one-site relative entropy. -/
 46935  theorem binary_relative_sixth_limit (k : ℝ) :
 46936      Tendsto (fun t : ℝ => (binaryRelativeAt k t-(9/4)*k^2*t^4)/t^6)
 46937        (𝓝[≠] 0) (𝓝 (-(9/2)*k^2+(9/8)*k^3)) := by
 46938    have hbase := (binary_entropy_cubic_limit k).comp quartic_negative_regular_parameter_tendsto
 46939    have hratio : Tendsto (fun t : ℝ => (-regularParameter t)^3/t^6)
 46940        (𝓝[≠] 0) (𝓝 (-1)) := by
 46941      have h := quartic_regular_parameter_ratio.neg.pow 3
 46942      norm_num at h
 46943      apply h.congr'
 46944      filter_upwards [quartic_punctured_time_nonzero] with t ht0
 46945      field_simp [ht0]
 46946    have h := (hbase.mul hratio).add
 46947      (regular_parameter_square_sixth_limit.const_mul ((9/4)*k^2))
 46948    have hvalue : (-(9/8)*k^3)*(-1)+((9/4)*k^2)*(-2) =
 46949        -(9/2)*k^2+(9/8)*k^3 := by ring
 46950    rw [hvalue] at h
 46951    apply h.congr'
 46952    filter_upwards [quartic_punctured_time_nonzero] with t ht0
 46953    have hh : regularParameter t ≠ 0 := ne_of_gt (regular_parameter_positive t ht0)
 46954    have he : 1/3+k*(-regularParameter t)=1/3-k*regularParameter t := by ring
 46955    simp only [Function.comp_def, he, binaryRelativeAt]
 46956    field_simp [ht0, hh]
 46957    ring
 46958  
 46959  /-- The normalized relative entropy, extended by the field convention at zero. -/
 46960  def entropyClockRatio (k t : ℝ) : ℝ :=
 46961    binaryRelativeAt k t / ((9/4)*k^2*t^4)
 46962  
 46963  /-- An oriented fourth-root reading; orientation and normalization are explicit. -/
 46964  def entropyReadClock (k t : ℝ) : ℝ :=
 46965    t * Real.sqrt (Real.sqrt (entropyClockRatio k t))
 46966  
 46967  theorem entropy_read_clock_zero (k : ℝ) : entropyReadClock k 0 = 0 := by
 46968    simp [entropyReadClock]
 46969  
 46970  theorem entropy_clock_ratio_limit (k : ℝ) (hk : k ≠ 0) :
 46971      Tendsto (entropyClockRatio k) (𝓝[≠] 0) (𝓝 1) := by
 46972    have h := (binary_relative_quartic_limit k).div_const ((9/4)*k^2)
 46973    have ha : (9/4:ℝ)*k^2 ≠ 0 := mul_ne_zero (by norm_num) (pow_ne_zero _ hk)
 46974    have hv : ((9/4:ℝ)*k^2)/((9/4)*k^2) = 1 := div_self ha
 46975    rw [hv] at h
 46976    apply h.congr'
 46977    exact Filter.Eventually.of_forall (fun t => by
 46978      dsimp [entropyClockRatio]
 46979      ring)
 46980  
 46981  theorem entropy_clock_ratio_correction (k : ℝ) (hk : k ≠ 0) :
 46982      Tendsto (fun t => (entropyClockRatio k t-1)/t^2)
 46983        (𝓝[≠] 0) (𝓝 (-2+k/2)) := by
 46984    have h := (binary_relative_sixth_limit k).div_const ((9/4)*k^2)
 46985    have hv : (-(9/2:ℝ)*k^2+(9/8)*k^3)/((9/4)*k^2) = -2+k/2 := by
 46986      field_simp [hk]; ring
 46987    rw [hv] at h
 46988    apply h.congr'
 46989    filter_upwards [quartic_punctured_time_nonzero] with t ht
 46990    dsimp [entropyClockRatio]
 46991    field_simp [hk, ht]
 46992  
 46993  theorem entropy_clock_root_limit (k : ℝ) (hk : k ≠ 0) :
 46994      Tendsto (fun t => Real.sqrt (Real.sqrt (entropyClockRatio k t)))
 46995        (𝓝[≠] 0) (𝓝 1) := by
 46996    simpa only [Real.sqrt_one] using (entropy_clock_ratio_limit k hk).sqrt.sqrt
 46997  
 46998  /-- A real fourth-root correction, with the nonnegative branch displayed. -/
 46999  theorem fourth_root_correction_identity (r t : ℝ) (hr : 0 ≤ r) (ht : t ≠ 0) :
 47000      (t*Real.sqrt (Real.sqrt r)-t)/t^3 =
 47001        ((r-1)/t^2) /
 47002          ((Real.sqrt (Real.sqrt r))^3 + (Real.sqrt (Real.sqrt r))^2 +
 47003            Real.sqrt (Real.sqrt r) + 1) := by
 47004    let z := Real.sqrt (Real.sqrt r)
 47005    have hz : 0 ≤ z := Real.sqrt_nonneg _
 47006    have hz4 : z^4 = r := by
 47007      calc
 47008        z^4 = (z^2)^2 := by ring
 47009        _ = (Real.sqrt r)^2 := by rw [Real.sq_sqrt (Real.sqrt_nonneg r)]
 47010        _ = r := Real.sq_sqrt hr
 47011    have hpoly : (z-1)*(z^3+z^2+z+1)=r-1 := by
 47012      rw [← hz4]
 47013      ring
 47014    have hp : 0 < z^3+z^2+z+1 := by positivity
 47015    change (t*z-t)/t^3 = ((r-1)/t^2)/(z^3+z^2+z+1)
 47016    calc
 47017      (t*z-t)/t^3 = (z-1)/t^2 := by field_simp [ht]
 47018      _ = ((r-1)/t^2)/(z^3+z^2+z+1) := by
 47019        apply (eq_div_iff (ne_of_gt hp)).mpr
 47020        rw [div_mul_eq_mul_div, hpoly]
 47021  
 47022  /-- The cubic coefficient of the actual entropy reading, before inversion. -/
 47023  theorem entropy_read_clock_cubic_limit (k : ℝ) (hk : k ≠ 0) :
 47024      Tendsto (fun t => (entropyReadClock k t-t)/t^3)
 47025        (𝓝[≠] 0) (𝓝 (-(1/2)+k/8)) := by
 47026    have hz := entropy_clock_root_limit k hk
 47027    have hd := ((hz.pow 3).add (hz.pow 2)).add hz |>.add_const 1
 47028    have h := (entropy_clock_ratio_correction k hk).div hd (by norm_num)
 47029    have hv : (-2+k/2)/((1:ℝ)^3+1^2+1+1)=-(1/2)+k/8 := by ring
 47030    rw [hv] at h
 47031    apply h.congr'
 47032    have hp : ∀ᶠ t in 𝓝[≠] (0:ℝ), 0 < entropyClockRatio k t :=
 47033      (entropy_clock_ratio_limit k hk).eventually (lt_mem_nhds (by norm_num : (0:ℝ)<1))
 47034    filter_upwards [hp, quartic_punctured_time_nonzero] with t ht ht0
 47035    exact (fourth_root_correction_identity (entropyClockRatio k t) t ht.le ht0).symm
 47036  
 47037  theorem entropy_read_clock_ratio_limit (k : ℝ) (hk : k ≠ 0) :
 47038      Tendsto (fun t => entropyReadClock k t/t) (𝓝[≠] 0) (𝓝 1) := by
 47039    apply (entropy_clock_root_limit k hk).congr'
 47040    filter_upwards [quartic_punctured_time_nonzero] with t ht
 47041    dsimp [entropyReadClock]
 47042    field_simp
 47043  
 47044  /-- At nonzero time the fourth power is exactly the existing relative entropy. -/
 47045  theorem entropy_read_clock_fourth_power (k t : ℝ)
 47046      (hk : 0 < k) (hb : k ≤ 1/12) (ht : t ≠ 0) :
 47047      ((9/4)*k^2) * (entropyReadClock k t)^4 = binaryRelativeAt k t := by
 47048    have hr : 0 ≤ entropyClockRatio k t := by
 47049      exact div_nonneg (binary_relative_nonnegative k t hk.le hb) (by positivity)
 47050    have hroot : (Real.sqrt (Real.sqrt (entropyClockRatio k t)))^4 =
 47051        entropyClockRatio k t := by
 47052      calc
 47053        _ = ((Real.sqrt (Real.sqrt (entropyClockRatio k t)))^2)^2 := by ring
 47054        _ = (Real.sqrt (entropyClockRatio k t))^2 := by
 47055          rw [Real.sq_sqrt (Real.sqrt_nonneg _)]
 47056        _ = _ := Real.sq_sqrt hr
 47057    rw [entropyReadClock, mul_pow, hroot]
 47058    unfold entropyClockRatio
 47059    field_simp [ne_of_gt hk, ht]
 47060  
 47061  #print axioms entropyClockRatio
 47062  #print axioms entropyReadClock
 47063  #print axioms entropy_read_clock_zero
 47064  #print axioms entropy_clock_ratio_limit
 47065  #print axioms entropy_clock_ratio_correction
 47066  #print axioms entropy_clock_root_limit
 47067  #print axioms fourth_root_correction_identity
 47068  #print axioms entropy_read_clock_cubic_limit
 47069  #print axioms entropy_read_clock_ratio_limit
 47070  #print axioms entropy_read_clock_fourth_power
 47071  
 47072  #print axioms primitive_cubic_limit
 47073  #print axioms binaryEntropySlope
 47074  #print axioms binaryEntropyCurvature
 47075  #print axioms binary_entropy_slope_zero
 47076  #print axioms binary_entropy_curvature_zero
 47077  #print axioms binary_entropy_curvature_derivative_zero
 47078  #print axioms binary_entropy_positive_near
 47079  #print axioms binary_entropy_slope_derivative
 47080  #print axioms binary_entropy_actual_derivative
 47081  #print axioms binary_entropy_slope_quadratic_limit
 47082  #print axioms binary_entropy_cubic_limit
 47083  #print axioms regular_parameter_square_sixth_limit
 47084  #print axioms binary_relative_sixth_limit
 47085  end
 47086  end ChatgptAudit.Clock040
 47087  ''',
 47088      "TGLExt/StateClockObstruction.lean":
 47089  r'''-- ---------------------------------------------------------------------
 47090  -- PEDRA DA BANCADA CHATGPT — ENTREGA_040 (06/09/2026), transposta em 06/09/2026
 47091  -- Lote 039..041 (ORDEM_008 cumprida: zero instancias anonimas; lote compilado junto em diretorio limpo).
 47092  --   039: CONE LOCAL E FILTRO — coordenadas de Herm2, produtos externos positivos singulares, rigidez
 47093  --   quadratica condicional, filtro e fase dos logaritmos locais (fatores, sinais, det, nao unitalidade),
 47094  --   reducao global ao bloco 0 (igualdade de operadores, compressao GNS). NAO pago: Delta^(it) como boost
 47095  --   sobre a tetrade (a obstrucao finita anterior segue). 040 (resposta a ORDEM_009): OBSTRUCAO PRECISA —
 47096  --   o fluxo modular do estado fixo nao percorre a curva de estados; o relogio de Fisher (lambda_F = 1/2 - 3k/16)
 47097  --   e toda inversa normalizada do relogio entropico (lambda_D = 1/2 - k/8) FALHAM no casamento quartico da
 47098  --   familia de um sitio (excedem lambda* = 1/2 - 9B2/(8 log2 B) - eta O/(2 log2 B)) embora preservem o
 47099  --   quadratico; o relogio afim da lambda = 0; a rede A(I) <= A(J) sse I <= J com representacao local fiel;
 47100  --   NEGATIVO: a area NAO e escalar so da algebra e do estado (dois protocolos de tangentes, duas densidades).
 47101  --   H3 (habitante) segue OPEN — o tipo canonico foi usado para PROVAR o negativo. 041: FLUXO DE CALOR efetivo
 47102  --   Q(t) = int_0^t -kappa u m A(u) du ligado por teorema a metrica/geodesica/waveMatter/Jacobi; a igualdade
 47103  --   FINITA exata Q = kappa eta (A-1)/(2 pi) FALHA (C/t^4 -> kappa eta (a^2+c^2)/(24 pi) > 0); a relacao
 47104  --   infinitesimal segue compativel. Estatuto [REAL / DERIVED / INPUT / OPEN]: familia especificada; area
 47105  --   fisica, EquilibriumScreenData compativel, materia/geometria/normalizacao e reconstrucao geral OPEN.
 47106  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 16/16, 18/18, 8/8; 3/3 auditores exit 0;
 47107  --   recompilacao INDEPENDENTE 11/11, axiomas no trio; guarda de colisao; enunciados lidos.
 47108  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito: zero anonimas).
 47109  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 47110  -- ---------------------------------------------------------------------
 47111  import TGLExt.SummableGravityControls
 47112  import TGLExt.ProfileFlowTransport
 47113  import TGLExt.ChainVolume
 47114  import Mathlib.Analysis.Calculus.Deriv.Comp
 47115  import Mathlib.Analysis.Calculus.Deriv.Add
 47116  
 47117  set_option autoImplicit false
 47118  set_option maxHeartbeats 1800000
 47119  
 47120  namespace ChatgptAudit.Clock040
 47121  open Matrix Filter Topology TGLExt ChatgptAudit
 47122    ChatgptAudit.Response028 ChatgptAudit.Profile026
 47123    ChatgptAudit.Transport027 ChatgptAudit.Thermal025
 47124  noncomputable section
 47125  
 47126  /-- The profile is unchanged by reversing the external state parameter. -/
 47127  theorem amplitude_profile_even (b : SummableAmplitude) (t : ℝ) :
 47128      amplitudeProfile b (-t) = amplitudeProfile b t := by
 47129    apply site_profiles_eq_of_weights
 47130    funext n
 47131    simp only [amplitudeProfile, regularParameter, neg_sq]
 47132  
 47133  /-- Equality concerns the entire actual global vector state, not just its local weights. -/
 47134  theorem amplitude_state_even (b : SummableAmplitude) (t : ℝ) :
 47135      amplitudeState b (-t) = amplitudeState b t := by
 47136    have hstate :
 47137        ∀ (Q₁ Q₂ : SiteProfile)
 47138          (h₁ : 0 < profileAffinityLimit thirdThermalReference Q₁)
 47139          (h₂ : 0 < profileAffinityLimit thirdThermalReference Q₂),
 47140          Q₁ = Q₂ →
 47141          globalProfileState thirdThermalReference Q₁ h₁ =
 47142            globalProfileState thirdThermalReference Q₂ h₂ := by
 47143      intro Q₁ Q₂ h₁ h₂ hQ
 47144      subst Q₂
 47145      rfl
 47146    exact hstate _ _ _ _ (amplitude_profile_even b t)
 47147  
 47148  /-- An instantaneous scalar reading of an even curve has zero bilateral derivative,
 47149      whenever that derivative exists. No separate regularity of the reading is assumed. -/
 47150  theorem even_curve_reading_derivative_zero {α : Type*}
 47151      (E : ℝ → α) (hE : ∀ t : ℝ, E (-t) = E t) (F : α → ℝ)
 47152      {d : ℝ} (hd : HasDerivAt (fun t : ℝ => F (E t)) d 0) : d = 0 := by
 47153    have houter : HasDerivAt (fun t : ℝ => F (E t)) d (-(0 : ℝ)) := by
 47154      simpa only [neg_zero] using hd
 47155    have hneg : HasDerivAt (fun t : ℝ => F (E (-t))) (d * (-1)) 0 :=
 47156      houter.comp 0 (hasDerivAt_neg (0 : ℝ))
 47157    have hsame : HasDerivAt (fun t : ℝ => F (E t)) (-d) 0 := by
 47158      simpa only [hE, mul_neg_one] using hneg
 47159    have heq := hd.unique hsame
 47160    linarith
 47161  
 47162  theorem instantaneous_state_clock_derivative_zero (b : SummableAmplitude)
 47163      (F : ((TowerHilbert thirdThermalReference →L[ℂ]
 47164        TowerHilbert thirdThermalReference) → ℂ) → ℝ)
 47165      {d : ℝ} (hd : HasDerivAt (fun t : ℝ => F (amplitudeState b t)) d 0) :
 47166      d = 0 :=
 47167    even_curve_reading_derivative_zero (amplitudeState b) (amplitude_state_even b) F hd
 47168  
 47169  /-- This excludes a bilateral normalized clock of the instantaneous state alone.
 47170      It does not exclude an oriented branch or a reading of an entire history. -/
 47171  theorem no_normalized_instantaneous_state_clock (b : SummableAmplitude)
 47172      (F : ((TowerHilbert thirdThermalReference →L[ℂ]
 47173        TowerHilbert thirdThermalReference) → ℂ) → ℝ) :
 47174      ¬ HasDerivAt (fun t : ℝ => F (amplitudeState b t)) 1 0 := by
 47175    intro hd
 47176    have h := instantaneous_state_clock_derivative_zero b F hd
 47177    norm_num at h
 47178  
 47179  /-- The modular group of a fixed prepared profile fixes its prepared vector. -/
 47180  theorem amplitude_profile_flow_fixes_vector (b : SummableAmplitude) (u s : ℝ) :
 47181      profileModularFlow thirdThermalReference (amplitudeProfile b u)
 47182        (amplitude_profile_affinity_positive b u) s (amplitudeVector b u) =
 47183        amplitudeVector b u :=
 47184    profile_flow_fixes_vector thirdThermalReference (amplitudeProfile b u)
 47185      (amplitude_profile_affinity_positive b u) s
 47186  
 47187  /-- Modular time evolves observables while preserving the state of the fixed profile. -/
 47188  theorem amplitude_profile_flow_stationary (b : SummableAmplitude) (u s : ℝ)
 47189      (A : TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference) :
 47190      amplitudeState b u
 47191        (profileFlowConjugation thirdThermalReference (amplitudeProfile b u)
 47192          (amplitude_profile_affinity_positive b u) s A) =
 47193        amplitudeState b u A :=
 47194    profile_flow_preserves_state thirdThermalReference (amplitudeProfile b u)
 47195      (amplitude_profile_affinity_positive b u) s A
 47196  
 47197  /-- A site observable reads the changing weight of the already constructed state. -/
 47198  theorem amplitude_state_site_mark (b : SummableAmplitude) (t : ℝ) (n : ℕ) :
 47199      amplitudeState b t (siteMark thirdThermalReference n) =
 47200        ((1/3 - b.value n * regularParameter t : ℝ) : ℂ) := by
 47201    have h := siteMark_state (P := amplitudeProfile b t) n
 47202    change omegaState (amplitudeProfile b t)
 47203        (towerPi (amplitudeProfile b t) (N := n)
 47204          (lastSiteMatrix n (Matrix.single (0 : Fin 2) 0 (1 : ℂ)))) = _ at h
 47205    rw [omegaState_pi] at h
 47206    change amplitudeState b t
 47207        (towerPi thirdThermalReference (N := n)
 47208          (lastSiteMatrix n (Matrix.single (0 : Fin 2) 0 (1 : ℂ)))) = _
 47209    rw [amplitude_state_local b t n]
 47210    exact h
 47211  
 47212  /-- Any positive site amplitude distinguishes every nonzero state time from time zero. -/
 47213  theorem amplitude_state_not_initial (b : SummableAmplitude) (n : ℕ)
 47214      (hn : 0 < b.value n) (t : ℝ) (ht : t ≠ 0) :
 47215      amplitudeState b t ≠ amplitudeState b 0 := by
 47216    intro heq
 47217    have h := congrArg Complex.re (congrFun heq (siteMark thirdThermalReference n))
 47218    rw [amplitude_state_site_mark b t n, amplitude_state_site_mark b 0 n] at h
 47219    simp only [Complex.ofReal_re, regular_parameter_zero, mul_zero, sub_zero] at h
 47220    have hp := mul_pos hn (regular_parameter_positive t ht)
 47221    linarith
 47222  
 47223  theorem amplitude_state_eq_initial_time_zero (b : SummableAmplitude) (n : ℕ)
 47224      (hn : 0 < b.value n) (t : ℝ)
 47225      (heq : amplitudeState b t = amplitudeState b 0) : t = 0 := by
 47226    by_contra ht
 47227    exact amplitude_state_not_initial b n hn t ht heq
 47228  
 47229  /-- A noninitial state is not on the modular orbit of the initial state. -/
 47230  theorem amplitude_modular_orbit_not_state (b : SummableAmplitude) (n : ℕ)
 47231      (hn : 0 < b.value n) (t : ℝ) (ht : t ≠ 0) (s : ℝ) :
 47232      amplitudeState b t ≠
 47233        (fun A : TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference =>
 47234          amplitudeState b 0
 47235            (profileFlowConjugation thirdThermalReference (amplitudeProfile b 0)
 47236              (amplitude_profile_affinity_positive b 0) s A)) := by
 47237    intro heq
 47238    apply amplitude_state_not_initial b n hn t ht
 47239    exact heq.trans (funext (amplitude_profile_flow_stationary b 0 s))
 47240  
 47241  /-- No time change with derivative one can turn the stationary modular orbit into
 47242      the nonzero amplitude curve, even when agreement is required only near zero.
 47243      Modular time is arbitrary here; stationarity does not select a cubic coefficient. -/
 47244  theorem no_normalized_modular_reparametrization (b : SummableAmplitude) (n : ℕ)
 47245      (hn : 0 < b.value n) (tau sigma : ℝ → ℝ)
 47246      (htau : HasDerivAt tau 1 0) :
 47247      ¬ (∀ᶠ t : ℝ in 𝓝 0,
 47248        amplitudeState b (tau t) =
 47249          (fun A : TowerHilbert thirdThermalReference →L[ℂ] TowerHilbert thirdThermalReference =>
 47250            amplitudeState b 0
 47251              (profileFlowConjugation thirdThermalReference (amplitudeProfile b 0)
 47252                (amplitude_profile_affinity_positive b 0) (sigma t) A))) := by
 47253    intro horbit
 47254    have hevent : tau =ᶠ[𝓝 0] (fun _ : ℝ => 0) := by
 47255      filter_upwards [horbit] with t ht
 47256      apply amplitude_state_eq_initial_time_zero b n hn (tau t)
 47257      exact ht.trans (funext (amplitude_profile_flow_stationary b 0 (sigma t)))
 47258    have hzero : HasDerivAt tau 0 0 :=
 47259      (hasDerivAt_const (0 : ℝ) (0 : ℝ)).congr_of_eventuallyEq hevent
 47260    have hbad := htau.unique hzero
 47261    norm_num at hbad
 47262  
 47263  /-- The zero-amplitude curve is constant. Its reference remains the nonuniform
 47264      one-third profile, so this is not a tracial-limit assertion. -/
 47265  theorem zero_amplitude_curve_constant (t u : ℝ) :
 47266      amplitudeState zeroAmplitude t = amplitudeState zeroAmplitude u := by
 47267    funext A
 47268    rw [zero_amplitude_state, zero_amplitude_state]
 47269  
 47270  theorem zero_amplitude_site_weight (t : ℝ) (n : ℕ) :
 47271      amplitudeState zeroAmplitude t (siteMark thirdThermalReference n) = (1/3 : ℂ) := by
 47272    rw [zero_amplitude_state, siteMark_state]
 47273    norm_num [thirdThermalReference]
 47274  
 47275  theorem zero_amplitude_site_weight_ne_half (t : ℝ) (n : ℕ) :
 47276      amplitudeState zeroAmplitude t (siteMark thirdThermalReference n) ≠ (1/2 : ℂ) := by
 47277    rw [zero_amplitude_site_weight]
 47278    norm_num
 47279  
 47280  #print axioms amplitude_profile_even
 47281  #print axioms amplitude_state_even
 47282  #print axioms even_curve_reading_derivative_zero
 47283  #print axioms instantaneous_state_clock_derivative_zero
 47284  #print axioms no_normalized_instantaneous_state_clock
 47285  #print axioms amplitude_profile_flow_fixes_vector
 47286  #print axioms amplitude_profile_flow_stationary
 47287  #print axioms amplitude_state_site_mark
 47288  #print axioms amplitude_state_not_initial
 47289  #print axioms amplitude_state_eq_initial_time_zero
 47290  #print axioms amplitude_modular_orbit_not_state
 47291  #print axioms no_normalized_modular_reparametrization
 47292  #print axioms zero_amplitude_curve_constant
 47293  #print axioms zero_amplitude_site_weight
 47294  #print axioms zero_amplitude_site_weight_ne_half
 47295  
 47296  end
 47297  end ChatgptAudit.Clock040
 47298  ''',
 47299      "TGLExt/IntrinsicFisherClock.lean":
 47300  r'''-- ---------------------------------------------------------------------
 47301  -- PEDRA DA BANCADA CHATGPT — ENTREGA_040 (06/09/2026), transposta em 06/09/2026
 47302  -- Lote 039..041 (ORDEM_008 cumprida: zero instancias anonimas; lote compilado junto em diretorio limpo).
 47303  --   039: CONE LOCAL E FILTRO — coordenadas de Herm2, produtos externos positivos singulares, rigidez
 47304  --   quadratica condicional, filtro e fase dos logaritmos locais (fatores, sinais, det, nao unitalidade),
 47305  --   reducao global ao bloco 0 (igualdade de operadores, compressao GNS). NAO pago: Delta^(it) como boost
 47306  --   sobre a tetrade (a obstrucao finita anterior segue). 040 (resposta a ORDEM_009): OBSTRUCAO PRECISA —
 47307  --   o fluxo modular do estado fixo nao percorre a curva de estados; o relogio de Fisher (lambda_F = 1/2 - 3k/16)
 47308  --   e toda inversa normalizada do relogio entropico (lambda_D = 1/2 - k/8) FALHAM no casamento quartico da
 47309  --   familia de um sitio (excedem lambda* = 1/2 - 9B2/(8 log2 B) - eta O/(2 log2 B)) embora preservem o
 47310  --   quadratico; o relogio afim da lambda = 0; a rede A(I) <= A(J) sse I <= J com representacao local fiel;
 47311  --   NEGATIVO: a area NAO e escalar so da algebra e do estado (dois protocolos de tangentes, duas densidades).
 47312  --   H3 (habitante) segue OPEN — o tipo canonico foi usado para PROVAR o negativo. 041: FLUXO DE CALOR efetivo
 47313  --   Q(t) = int_0^t -kappa u m A(u) du ligado por teorema a metrica/geodesica/waveMatter/Jacobi; a igualdade
 47314  --   FINITA exata Q = kappa eta (A-1)/(2 pi) FALHA (C/t^4 -> kappa eta (a^2+c^2)/(24 pi) > 0); a relacao
 47315  --   infinitesimal segue compativel. Estatuto [REAL / DERIVED / INPUT / OPEN]: familia especificada; area
 47316  --   fisica, EquilibriumScreenData compativel, materia/geometria/normalizacao e reconstrucao geral OPEN.
 47317  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 16/16, 18/18, 8/8; 3/3 auditores exit 0;
 47318  --   recompilacao INDEPENDENTE 11/11, axiomas no trio; guarda de colisao; enunciados lidos.
 47319  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito: zero anonimas).
 47320  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 47321  -- ---------------------------------------------------------------------
 47322  import TGLExt.BinaryRelativeQuartic
 47323  import Mathlib.Analysis.Calculus.Taylor
 47324  import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
 47325  
 47326  set_option autoImplicit false
 47327  set_option maxHeartbeats 5000000
 47328  
 47329  namespace ChatgptAudit.Clock040
 47330  open Filter Set TGLExt ChatgptAudit.Micro021 ChatgptAudit.Response028
 47331  open scoped Topology
 47332  noncomputable section
 47333  
 47334  /- A single-site Fisher path, with an explicit orientation and square-clock
 47335  normalization. No uniqueness or spacetime interpretation of this clock is assumed. -/
 47336  
 47337  def fisherAngularRate (k : ℝ) : ℝ :=
 47338    k / (2 * Real.sqrt (1 / 3 : ℝ) * Real.sqrt (2 / 3 : ℝ))
 47339  
 47340  def fisherSineCoordinate (k x : ℝ) : ℝ :=
 47341    Real.sqrt (1 / 3 : ℝ) * Real.cos (fisherAngularRate k * x) -
 47342      Real.sqrt (2 / 3 : ℝ) * Real.sin (fisherAngularRate k * x)
 47343  
 47344  def fisherCosineCoordinate (k x : ℝ) : ℝ :=
 47345    Real.sqrt (2 / 3 : ℝ) * Real.cos (fisherAngularRate k * x) +
 47346      Real.sqrt (1 / 3 : ℝ) * Real.sin (fisherAngularRate k * x)
 47347  
 47348  def fisherAffineWeight (k x : ℝ) : ℝ := (fisherSineCoordinate k x)^2
 47349  
 47350  def fisherAffineTangent (k x : ℝ) : ℝ :=
 47351    -2 * fisherAngularRate k * fisherSineCoordinate k x * fisherCosineCoordinate k x
 47352  
 47353  def fisherWeight (k u : ℝ) : ℝ := fisherAffineWeight k (u^2)
 47354  
 47355  def fisherWeightTangent (k u : ℝ) : ℝ := fisherAffineTangent k (u^2) * (2*u)
 47356  
 47357  def fisherLengthPrimitive (k u : ℝ) : ℝ := 2 * fisherAngularRate k * u^2
 47358  
 47359  /-- The square of the original parameter, obtained by solving h(t)=(p-q)/k. -/
 47360  def fisherClockSquare (k u : ℝ) : ℝ :=
 47361    ((1 / 3 : ℝ) - fisherWeight k u) / (k - 1 / 3 + fisherWeight k u)
 47362  
 47363  /-- The oriented inverse clock. Its normalizing quotient is used only near zero. -/
 47364  def fisherOriginalTime (k u : ℝ) : ℝ :=
 47365    u * Real.sqrt (fisherClockSquare k u / u^2)
 47366  
 47367  theorem fisher_angular_rate_square (k : ℝ) :
 47368      (fisherAngularRate k)^2 = (9 / 8 : ℝ)*k^2 := by
 47369    simp only [fisherAngularRate, div_pow, mul_pow,
 47370      Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 1/3),
 47371      Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2/3)]
 47372    ring
 47373  
 47374  theorem fisher_angular_rate_positive (k : ℝ) (hk : 0<k) :
 47375      0<fisherAngularRate k := by
 47376    unfold fisherAngularRate
 47377    positivity
 47378  
 47379  theorem fisher_coordinates_normalized (k x : ℝ) :
 47380      (fisherSineCoordinate k x)^2+(fisherCosineCoordinate k x)^2=1 := by
 47381    have ha := Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 1/3)
 47382    have hc := Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2/3)
 47383    have ht := Real.sin_sq_add_cos_sq (fisherAngularRate k*x)
 47384    calc
 47385      (fisherSineCoordinate k x)^2+(fisherCosineCoordinate k x)^2 =
 47386          ((Real.sqrt (1/3 : ℝ))^2+(Real.sqrt (2/3 : ℝ))^2) *
 47387            ((Real.sin (fisherAngularRate k*x))^2+(Real.cos (fisherAngularRate k*x))^2) := by
 47388        dsimp [fisherSineCoordinate, fisherCosineCoordinate]
 47389        ring
 47390      _ = 1 := by rw [ha, hc, ht]; norm_num
 47391  
 47392  theorem fisher_sine_derivative (k x : ℝ) :
 47393      HasDerivAt (fisherSineCoordinate k)
 47394        (-fisherAngularRate k * fisherCosineCoordinate k x) x := by
 47395    have hd := (hasDerivAt_id x).const_mul (fisherAngularRate k)
 47396    have hh := (hd.cos.const_mul (Real.sqrt (1/3 : ℝ))).sub
 47397      (hd.sin.const_mul (Real.sqrt (2/3 : ℝ)))
 47398    exact hh.congr_deriv (by dsimp [fisherCosineCoordinate]; ring)
 47399  
 47400  theorem fisher_cosine_derivative (k x : ℝ) :
 47401      HasDerivAt (fisherCosineCoordinate k)
 47402        (fisherAngularRate k * fisherSineCoordinate k x) x := by
 47403    have hd := (hasDerivAt_id x).const_mul (fisherAngularRate k)
 47404    have hh := (hd.cos.const_mul (Real.sqrt (2/3 : ℝ))).add
 47405      (hd.sin.const_mul (Real.sqrt (1/3 : ℝ)))
 47406    exact hh.congr_deriv (by dsimp [fisherSineCoordinate]; ring)
 47407  
 47408  theorem fisher_affine_derivative (k x : ℝ) :
 47409      HasDerivAt (fisherAffineWeight k) (fisherAffineTangent k x) x := by
 47410    exact ((fisher_sine_derivative k x).pow 2).congr_deriv
 47411      (by dsimp [fisherAffineTangent]; ring)
 47412  
 47413  theorem fisher_affine_tangent_derivative (k x : ℝ) :
 47414      HasDerivAt (fisherAffineTangent k)
 47415        (2*(fisherAngularRate k)^2*
 47416          ((fisherCosineCoordinate k x)^2-(fisherSineCoordinate k x)^2)) x := by
 47417    have hh := ((fisher_sine_derivative k x).const_mul
 47418      (-2*fisherAngularRate k)).mul (fisher_cosine_derivative k x)
 47419    exact hh.congr_deriv (by ring)
 47420  
 47421  theorem fisher_affine_deriv (k : ℝ) :
 47422      deriv (fisherAffineWeight k)=fisherAffineTangent k := by
 47423    funext x
 47424    exact (fisher_affine_derivative k x).deriv
 47425  
 47426  theorem fisher_affine_zero (k : ℝ) : fisherAffineWeight k 0=1/3 := by
 47427    simp [fisherAffineWeight, fisherSineCoordinate]
 47428  
 47429  theorem fisher_affine_first_zero (k : ℝ) :
 47430      iteratedDeriv 1 (fisherAffineWeight k) 0 = -k := by
 47431    rw [iteratedDeriv_one, fisher_affine_deriv]
 47432    have ha : Real.sqrt (1/3 : ℝ)≠0 := ne_of_gt (Real.sqrt_pos.mpr (by norm_num))
 47433    have hc : Real.sqrt (2/3 : ℝ)≠0 := ne_of_gt (Real.sqrt_pos.mpr (by norm_num))
 47434    simp only [fisherAffineTangent, fisherSineCoordinate, fisherCosineCoordinate,
 47435      mul_zero, Real.cos_zero, Real.sin_zero, mul_one, sub_zero, add_zero]
 47436    unfold fisherAngularRate
 47437    field_simp [ha, hc]
 47438  
 47439  theorem fisher_affine_second_zero (k : ℝ) :
 47440      iteratedDeriv 2 (fisherAffineWeight k) 0 = (3/4 : ℝ)*k^2 := by
 47441    rw [iteratedDeriv_succ (n := 1), iteratedDeriv_one,
 47442      fisher_affine_deriv, (fisher_affine_tangent_derivative k 0).deriv]
 47443    simp only [fisherSineCoordinate, fisherCosineCoordinate, mul_zero,
 47444      Real.cos_zero, Real.sin_zero, mul_one, sub_zero, add_zero]
 47445    rw [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 1/3),
 47446      Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2/3), fisher_angular_rate_square]
 47447    ring
 47448  
 47449  theorem fisher_affine_contDiff (k : ℝ) : ContDiff ℝ 2 (fisherAffineWeight k) := by
 47450    unfold fisherAffineWeight fisherSineCoordinate
 47451    fun_prop
 47452  
 47453  theorem fisher_affine_taylor_two (k x : ℝ) :
 47454      taylorWithinEval (fisherAffineWeight k) 2 univ 0 x =
 47455        1/3-k*x+(3/8 : ℝ)*k^2*x^2 := by
 47456    norm_num [taylor_within_apply, Finset.sum_range_succ, iteratedDerivWithin_univ,
 47457      iteratedDeriv_zero, fisher_affine_zero, fisher_affine_first_zero,
 47458      fisher_affine_second_zero]
 47459    ring
 47460  
 47461  theorem fisher_affine_taylor_limit (k : ℝ) :
 47462      Tendsto (fun x : ℝ =>
 47463        (fisherAffineWeight k x-(1/3-k*x+(3/8 : ℝ)*k^2*x^2))/x^2)
 47464        (𝓝 0) (𝓝 0) := by
 47465    have hh := Real.taylor_tendsto (f := fisherAffineWeight k)
 47466      (x₀ := 0) (n := 2) (s := univ) convex_univ (mem_univ 0)
 47467      (fisher_affine_contDiff k).contDiffOn
 47468    simpa only [nhdsWithin_univ, sub_zero, fisher_affine_taylor_two] using hh
 47469  
 47470  theorem fisher_weight_derivative (k u : ℝ) :
 47471      HasDerivAt (fisherWeight k) (fisherWeightTangent k u) u := by
 47472    have hh := (fisher_affine_derivative k (u^2)).comp u ((hasDerivAt_id u).pow 2)
 47473    convert hh using 1
 47474    all_goals first | rfl | (simp [fisherWeightTangent])
 47475  
 47476  theorem fisher_weight_zero (k : ℝ) : fisherWeight k 0=1/3 := by
 47477    simpa only [fisherWeight, zero_pow (by decide : 2≠0)] using fisher_affine_zero k
 47478  
 47479  theorem fisher_weight_tendsto (k : ℝ) :
 47480      Tendsto (fisherWeight k) (𝓝 0) (𝓝 (1/3)) := by
 47481    simpa only [fisher_weight_zero] using (fisher_weight_derivative k 0).continuousAt.tendsto
 47482  
 47483  theorem fisher_weight_positive_near_zero (k : ℝ) :
 47484      ∀ᶠ u in 𝓝 (0 : ℝ), 0<fisherWeight k u ∧ fisherWeight k u<1 := by
 47485    exact (fisher_weight_tendsto k).eventually
 47486      (Ioo_mem_nhds (by norm_num : (0 : ℝ)<1/3) (by norm_num : (1/3 : ℝ)<1))
 47487  
 47488  theorem fisher_weight_quartic_limit (k : ℝ) :
 47489      Tendsto (fun u : ℝ => (fisherWeight k u-1/3+k*u^2)/u^4)
 47490        (𝓝[≠] 0) (𝓝 ((3/8 : ℝ)*k^2)) := by
 47491    have hs : Tendsto (fun u : ℝ => u^2) (𝓝[≠] 0) (𝓝 0) := by
 47492      simpa using (ChatgptAudit.Quartic037.quartic_time_tendsto_zero.pow 2)
 47493    have hh := ((fisher_affine_taylor_limit k).comp hs).add_const ((3/8 : ℝ)*k^2)
 47494    have he :
 47495        (fun u : ℝ => (fisherWeight k u-1/3+k*u^2)/u^4) =ᶠ[𝓝[≠] 0]
 47496        (fun u : ℝ =>
 47497          (fisherAffineWeight k (u^2)-
 47498            (1/3-k*(u^2)+(3/8 : ℝ)*k^2*(u^2)^2))/(u^2)^2+(3/8 : ℝ)*k^2) := by
 47499      filter_upwards [self_mem_nhdsWithin] with u hu
 47500      have hu0 : u≠0 := hu
 47501      dsimp [fisherWeight]
 47502      field_simp [hu0]
 47503      ring
 47504    exact (tendsto_congr' he).2 (by simpa only [Function.comp_def, zero_add] using hh)
 47505  
 47506  /-- Fisher is computed from the two differentiated probabilities of this curve. -/
 47507  theorem fisher_weight_fisher (k u : ℝ)
 47508      (hp : 0<fisherWeight k u) (hq : fisherWeight k u<1) :
 47509      diagonalFisher (siteW (fisherWeight k u))
 47510        (fun i : Fin 2 => if i=0 then fisherWeightTangent k u else -fisherWeightTangent k u) =
 47511          18*k^2*u^2 := by
 47512    have hp0 : fisherWeight k u≠0 := ne_of_gt hp
 47513    have hq0 : 1-fisherWeight k u≠0 := ne_of_gt (sub_pos.mpr hq)
 47514    have hcomp : 1-(fisherSineCoordinate k (u^2))^2 =
 47515        (fisherCosineCoordinate k (u^2))^2 := by
 47516      linarith [fisher_coordinates_normalized k (u^2)]
 47517    have hs0 : fisherSineCoordinate k (u^2)≠0 := by
 47518      intro hz
 47519      simp [fisherWeight, fisherAffineWeight, hz] at hp0
 47520    have hc0 : fisherCosineCoordinate k (u^2)≠0 := by
 47521      intro hz
 47522      have he : 1-fisherWeight k u=0 := by
 47523        change 1-(fisherSineCoordinate k (u^2))^2=0
 47524        rw [hcomp, hz]
 47525        norm_num
 47526      exact hq0 he
 47527    calc
 47528      diagonalFisher (siteW (fisherWeight k u))
 47529          (fun i : Fin 2 => if i=0 then fisherWeightTangent k u else -fisherWeightTangent k u) =
 47530          (fisherWeightTangent k u)^2/(fisherWeight k u*(1-fisherWeight k u)) := by
 47531        norm_num [diagonalFisher, siteW, Fin.sum_univ_two]
 47532        field_simp [hp0, hq0]
 47533        ring
 47534      _ = 16*(fisherAngularRate k)^2*u^2 := by
 47535        dsimp [fisherWeightTangent, fisherAffineTangent, fisherWeight, fisherAffineWeight]
 47536        rw [hcomp]
 47537        field_simp [hs0, hc0]
 47538        ring
 47539      _ = 18*k^2*u^2 := by rw [fisher_angular_rate_square]; ring
 47540  
 47541  theorem fisher_length_derivative (k u : ℝ) :
 47542      HasDerivAt (fisherLengthPrimitive k) (4*fisherAngularRate k*u) u := by
 47543    exact (((hasDerivAt_id u).pow 2).const_mul (2*fisherAngularRate k)).congr_deriv
 47544      (by simp only [id_eq]; ring)
 47545  
 47546  theorem fisher_length_speed (k u : ℝ) (hk : 0<k) (hu : 0≤u)
 47547      (hp : 0<fisherWeight k u) (hq : fisherWeight k u<1) :
 47548      Real.sqrt (diagonalFisher (siteW (fisherWeight k u))
 47549        (fun i : Fin 2 => if i=0 then fisherWeightTangent k u else -fisherWeightTangent k u)) =
 47550          deriv (fisherLengthPrimitive k) u := by
 47551    rw [fisher_weight_fisher k u hp hq, (fisher_length_derivative k u).deriv]
 47552    have he : 18*k^2*u^2=(4*fisherAngularRate k*u)^2 := by
 47553      rw [mul_pow, mul_pow, fisher_angular_rate_square]
 47554      ring
 47555    have hr := (fisher_angular_rate_positive k hk).le
 47556    rw [he, Real.sqrt_sq_eq_abs, abs_of_nonneg (by positivity : 0≤4*fisherAngularRate k*u)]
 47557  
 47558  theorem fisher_length_normalized (k u : ℝ) (hk : 0<k) :
 47559      fisherLengthPrimitive k u/(2*fisherAngularRate k)=u^2 := by
 47560    have hr : fisherAngularRate k≠0 := ne_of_gt (fisher_angular_rate_positive k hk)
 47561    unfold fisherLengthPrimitive
 47562    field_simp [hr]
 47563  
 47564  theorem fisher_weight_quadratic_limit (k : ℝ) :
 47565      Tendsto (fun u : ℝ => (1/3-fisherWeight k u)/u^2)
 47566        (𝓝[≠] 0) (𝓝 k) := by
 47567    have hs : Tendsto (fun u : ℝ => u^2) (𝓝[≠] 0) (𝓝 0) := by
 47568      simpa using (ChatgptAudit.Quartic037.quartic_time_tendsto_zero.pow 2)
 47569    have hconst : Tendsto (fun _ : ℝ => k) (𝓝[≠] 0) (𝓝 k) := tendsto_const_nhds
 47570    have hh := hconst.sub ((fisher_weight_quartic_limit k).mul hs)
 47571    have he : (fun u : ℝ => (1/3-fisherWeight k u)/u^2) =ᶠ[𝓝[≠] 0]
 47572        (fun u : ℝ => k-((fisherWeight k u-1/3+k*u^2)/u^4)*u^2) := by
 47573      filter_upwards [self_mem_nhdsWithin] with u hu
 47574      have hu0 : u≠0 := hu
 47575      field_simp [hu0]
 47576      ring
 47577    exact (tendsto_congr' he).2 (by simpa only [mul_zero, sub_zero] using hh)
 47578  
 47579  theorem fisher_clock_denominator_limit (k : ℝ) :
 47580      Tendsto (fun u : ℝ => k-1/3+fisherWeight k u) (𝓝[≠] 0) (𝓝 k) := by
 47581    have hh : Tendsto (fisherWeight k) (𝓝[≠] 0) (𝓝 (1/3)) :=
 47582      (fisher_weight_tendsto k).mono_left nhdsWithin_le_nhds
 47583    simpa only [sub_add_cancel] using hh.const_add (k-1/3)
 47584  
 47585  theorem fisher_clock_square_quadratic_limit (k : ℝ) (hk : 0<k) :
 47586      Tendsto (fun u : ℝ => fisherClockSquare k u/u^2)
 47587        (𝓝[≠] 0) (𝓝 1) := by
 47588    have hh := (fisher_weight_quadratic_limit k).div
 47589      (fisher_clock_denominator_limit k) (ne_of_gt hk)
 47590    have he : (fun u : ℝ => fisherClockSquare k u/u^2) =
 47591        (fun u : ℝ => ((1/3-fisherWeight k u)/u^2)/(k-1/3+fisherWeight k u)) := by
 47592      funext u
 47593      unfold fisherClockSquare
 47594      ring
 47595    rw [he]
 47596    rw [div_self (ne_of_gt hk)] at hh
 47597    convert hh using 1
 47598    all_goals rfl
 47599  
 47600  theorem fisher_clock_square_quartic_limit (k : ℝ) (hk : 0<k) :
 47601      Tendsto (fun u : ℝ => (fisherClockSquare k u-u^2)/u^4)
 47602        (𝓝[≠] 0) (𝓝 (1-(3/8 : ℝ)*k)) := by
 47603    have hh := ((fisher_weight_quartic_limit k).neg.add
 47604      (fisher_weight_quadratic_limit k)).div
 47605        (fisher_clock_denominator_limit k) (ne_of_gt hk)
 47606    have hden : ∀ᶠ u in 𝓝[≠] (0 : ℝ), k-1/3+fisherWeight k u≠0 :=
 47607      (fisher_clock_denominator_limit k).eventually_ne (ne_of_gt hk)
 47608    have he : (fun u : ℝ => (fisherClockSquare k u-u^2)/u^4) =ᶠ[𝓝[≠] 0]
 47609        (fun u : ℝ => (-(fisherWeight k u-1/3+k*u^2)/u^4+
 47610          (1/3-fisherWeight k u)/u^2)/(k-1/3+fisherWeight k u)) := by
 47611      filter_upwards [self_mem_nhdsWithin, hden] with u hu hd
 47612      have hu0 : u≠0 := hu
 47613      have hd3 : 3*k-1+3*fisherWeight k u≠0 := by
 47614        intro hz
 47615        apply hd
 47616        linarith
 47617      have hd3' : -1+fisherWeight k u*3+k*3≠0 := by
 47618        intro hz
 47619        apply hd
 47620        linarith
 47621      unfold fisherClockSquare
 47622      field_simp [hu0, hd, hd3, hd3']
 47623      all_goals ring
 47624    have hc : (-((3/8 : ℝ)*k^2)+k)/k=1-(3/8 : ℝ)*k := by
 47625      field_simp [ne_of_gt hk]
 47626      ring
 47627    apply (tendsto_congr' he).2
 47628    rw [hc] at hh
 47629    convert hh using 1
 47630    all_goals first | rfl | (funext u; simp only [Pi.div_apply]; ring)
 47631  
 47632  theorem fisher_clock_ratio_positive (k : ℝ) (hk : 0<k) :
 47633      ∀ᶠ u in 𝓝[≠] (0 : ℝ), 0<fisherClockSquare k u/u^2 :=
 47634    (fisher_clock_square_quadratic_limit k hk).eventually
 47635      (Ioi_mem_nhds (by norm_num : (0 : ℝ)<1))
 47636  
 47637  theorem fisher_original_time_zero (k : ℝ) : fisherOriginalTime k 0=0 := by
 47638    simp [fisherOriginalTime]
 47639  
 47640  theorem fisher_original_time_square (k : ℝ) (hk : 0<k) :
 47641      ∀ᶠ u in 𝓝[≠] (0 : ℝ), (fisherOriginalTime k u)^2=fisherClockSquare k u := by
 47642    filter_upwards [self_mem_nhdsWithin, fisher_clock_ratio_positive k hk] with u hu hp
 47643    have hu0 : u≠0 := hu
 47644    simp only [fisherOriginalTime, mul_pow, Real.sq_sqrt hp.le]
 47645    field_simp [hu0]
 47646  
 47647  /-- Exact equality of probabilities with the existing amplitude parameter h. -/
 47648  theorem fisher_original_time_realizes (k : ℝ) (hk : 0<k) :
 47649      ∀ᶠ u in 𝓝[≠] (0 : ℝ),
 47650        1/3-k*regularParameter (fisherOriginalTime k u)=fisherWeight k u := by
 47651    have hden : ∀ᶠ u in 𝓝[≠] (0 : ℝ), k-1/3+fisherWeight k u≠0 :=
 47652      (fisher_clock_denominator_limit k).eventually_ne (ne_of_gt hk)
 47653    filter_upwards [fisher_original_time_square k hk, hden] with u hs hd
 47654    have hd3 : 3*k-1+3*fisherWeight k u≠0 := by
 47655      intro hz
 47656      apply hd
 47657      linarith
 47658    have hd3' : -1+fisherWeight k u*3+k*3≠0 := by
 47659      intro hz
 47660      apply hd
 47661      linarith
 47662    have hsum : 1+fisherClockSquare k u=k/(k-1/3+fisherWeight k u) := by
 47663      unfold fisherClockSquare
 47664      field_simp [hd, hd3, hd3']
 47665      all_goals ring
 47666    unfold regularParameter
 47667    rw [hs, hsum]
 47668    unfold fisherClockSquare
 47669    field_simp [ne_of_gt hk, hd, hd3, hd3']
 47670    all_goals ring
 47671  
 47672  theorem fisher_original_time_ratio_limit (k : ℝ) (hk : 0<k) :
 47673      Tendsto (fun u : ℝ => fisherOriginalTime k u/u)
 47674        (𝓝[≠] 0) (𝓝 1) := by
 47675    have hh := (fisher_clock_square_quadratic_limit k hk).sqrt
 47676    have he : (fun u : ℝ => fisherOriginalTime k u/u) =ᶠ[𝓝[≠] 0]
 47677        (fun u : ℝ => Real.sqrt (fisherClockSquare k u/u^2)) := by
 47678      filter_upwards [self_mem_nhdsWithin] with u hu
 47679      have hu0 : u≠0 := hu
 47680      unfold fisherOriginalTime
 47681      field_simp [hu0]
 47682    exact (tendsto_congr' he).2 (by simpa only [Real.sqrt_one] using hh)
 47683  
 47684  /-- The cubic coefficient is extracted from the constructed inverse clock. -/
 47685  theorem fisher_original_time_cubic_limit (k : ℝ) (hk : 0<k) :
 47686      Tendsto (fun u : ℝ => (fisherOriginalTime k u-u)/u^3)
 47687        (𝓝[≠] 0) (𝓝 (1/2-(3/16 : ℝ)*k)) := by
 47688    have hs := (fisher_clock_square_quadratic_limit k hk).sqrt
 47689    have hd := hs.add_const 1
 47690    have hh := (fisher_clock_square_quartic_limit k hk).div hd
 47691      (by norm_num : Real.sqrt (1 : ℝ)+1≠0)
 47692    have he : (fun u : ℝ => (fisherOriginalTime k u-u)/u^3) =ᶠ[𝓝[≠] 0]
 47693        (fun u : ℝ => ((fisherClockSquare k u-u^2)/u^4)/
 47694          (Real.sqrt (fisherClockSquare k u/u^2)+1)) := by
 47695      filter_upwards [self_mem_nhdsWithin, fisher_clock_ratio_positive k hk] with u hu hp
 47696      have hu0 : u≠0 := hu
 47697      have hroot := Real.sq_sqrt hp.le
 47698      have hden : Real.sqrt (fisherClockSquare k u/u^2)+1≠0 := by positivity
 47699      have hnum :
 47700          (Real.sqrt (fisherClockSquare k u/u^2)-1)*
 47701            (Real.sqrt (fisherClockSquare k u/u^2)+1)=
 47702              fisherClockSquare k u/u^2-1 := by nlinarith
 47703      unfold fisherOriginalTime
 47704      calc
 47705        (u*Real.sqrt (fisherClockSquare k u/u^2)-u)/u^3 =
 47706            (Real.sqrt (fisherClockSquare k u/u^2)-1)/u^2 := by
 47707          field_simp [hu0]
 47708        _ = ((Real.sqrt (fisherClockSquare k u/u^2)-1)*
 47709            (Real.sqrt (fisherClockSquare k u/u^2)+1))/
 47710              (u^2*(Real.sqrt (fisherClockSquare k u/u^2)+1)) := by
 47711          field_simp [hu0, hden]
 47712        _ = (fisherClockSquare k u/u^2-1)/
 47713            (u^2*(Real.sqrt (fisherClockSquare k u/u^2)+1)) := by rw [hnum]
 47714        _ = ((fisherClockSquare k u-u^2)/u^4)/
 47715            (Real.sqrt (fisherClockSquare k u/u^2)+1) := by
 47716          field_simp [hu0, hden]
 47717    have hc : (1-(3/8 : ℝ)*k)/(Real.sqrt 1+1)=1/2-(3/16 : ℝ)*k := by
 47718      rw [Real.sqrt_one]
 47719      ring
 47720    apply (tendsto_congr' he).2
 47721    rw [hc] at hh
 47722    convert hh using 1
 47723    all_goals rfl
 47724  
 47725  theorem fisher_one_twenty_fourth_clock :
 47726      Tendsto (fun u : ℝ => (fisherOriginalTime (1/24) u-u)/u^3)
 47727        (𝓝[≠] 0) (𝓝 (63/128 : ℝ)) := by
 47728    convert fisher_original_time_cubic_limit (1/24) (by norm_num) using 1; norm_num
 47729  
 47730  #print axioms fisherAngularRate
 47731  #print axioms fisherSineCoordinate
 47732  #print axioms fisherCosineCoordinate
 47733  #print axioms fisherAffineWeight
 47734  #print axioms fisherAffineTangent
 47735  #print axioms fisherWeight
 47736  #print axioms fisherWeightTangent
 47737  #print axioms fisherLengthPrimitive
 47738  #print axioms fisherClockSquare
 47739  #print axioms fisherOriginalTime
 47740  #print axioms fisher_angular_rate_square
 47741  #print axioms fisher_angular_rate_positive
 47742  #print axioms fisher_coordinates_normalized
 47743  #print axioms fisher_sine_derivative
 47744  #print axioms fisher_cosine_derivative
 47745  #print axioms fisher_affine_derivative
 47746  #print axioms fisher_affine_tangent_derivative
 47747  #print axioms fisher_affine_deriv
 47748  #print axioms fisher_affine_zero
 47749  #print axioms fisher_affine_first_zero
 47750  #print axioms fisher_affine_second_zero
 47751  #print axioms fisher_affine_contDiff
 47752  #print axioms fisher_affine_taylor_two
 47753  #print axioms fisher_affine_taylor_limit
 47754  #print axioms fisher_weight_derivative
 47755  #print axioms fisher_weight_zero
 47756  #print axioms fisher_weight_tendsto
 47757  #print axioms fisher_weight_positive_near_zero
 47758  #print axioms fisher_weight_quartic_limit
 47759  #print axioms fisher_weight_fisher
 47760  #print axioms fisher_length_derivative
 47761  #print axioms fisher_length_speed
 47762  #print axioms fisher_length_normalized
 47763  #print axioms fisher_weight_quadratic_limit
 47764  #print axioms fisher_clock_denominator_limit
 47765  #print axioms fisher_clock_square_quadratic_limit
 47766  #print axioms fisher_clock_square_quartic_limit
 47767  #print axioms fisher_clock_ratio_positive
 47768  #print axioms fisher_original_time_zero
 47769  #print axioms fisher_original_time_square
 47770  #print axioms fisher_original_time_realizes
 47771  #print axioms fisher_original_time_ratio_limit
 47772  #print axioms fisher_original_time_cubic_limit
 47773  #print axioms fisher_one_twenty_fourth_clock
 47774  
 47775  end
 47776  end ChatgptAudit.Clock040
 47777  ''',
 47778      "TGLExt/AffineClockAndRegion.lean":
 47779  r'''-- ---------------------------------------------------------------------
 47780  -- PEDRA DA BANCADA CHATGPT — ENTREGA_040 (06/09/2026), transposta em 06/09/2026
 47781  -- Lote 039..041 (ORDEM_008 cumprida: zero instancias anonimas; lote compilado junto em diretorio limpo).
 47782  --   039: CONE LOCAL E FILTRO — coordenadas de Herm2, produtos externos positivos singulares, rigidez
 47783  --   quadratica condicional, filtro e fase dos logaritmos locais (fatores, sinais, det, nao unitalidade),
 47784  --   reducao global ao bloco 0 (igualdade de operadores, compressao GNS). NAO pago: Delta^(it) como boost
 47785  --   sobre a tetrade (a obstrucao finita anterior segue). 040 (resposta a ORDEM_009): OBSTRUCAO PRECISA —
 47786  --   o fluxo modular do estado fixo nao percorre a curva de estados; o relogio de Fisher (lambda_F = 1/2 - 3k/16)
 47787  --   e toda inversa normalizada do relogio entropico (lambda_D = 1/2 - k/8) FALHAM no casamento quartico da
 47788  --   familia de um sitio (excedem lambda* = 1/2 - 9B2/(8 log2 B) - eta O/(2 log2 B)) embora preservem o
 47789  --   quadratico; o relogio afim da lambda = 0; a rede A(I) <= A(J) sse I <= J com representacao local fiel;
 47790  --   NEGATIVO: a area NAO e escalar so da algebra e do estado (dois protocolos de tangentes, duas densidades).
 47791  --   H3 (habitante) segue OPEN — o tipo canonico foi usado para PROVAR o negativo. 041: FLUXO DE CALOR efetivo
 47792  --   Q(t) = int_0^t -kappa u m A(u) du ligado por teorema a metrica/geodesica/waveMatter/Jacobi; a igualdade
 47793  --   FINITA exata Q = kappa eta (A-1)/(2 pi) FALHA (C/t^4 -> kappa eta (a^2+c^2)/(24 pi) > 0); a relacao
 47794  --   infinitesimal segue compativel. Estatuto [REAL / DERIVED / INPUT / OPEN]: familia especificada; area
 47795  --   fisica, EquilibriumScreenData compativel, materia/geometria/normalizacao e reconstrucao geral OPEN.
 47796  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 16/16, 18/18, 8/8; 3/3 auditores exit 0;
 47797  --   recompilacao INDEPENDENTE 11/11, axiomas no trio; guarda de colisao; enunciados lidos.
 47798  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito: zero anonimas).
 47799  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 47800  -- ---------------------------------------------------------------------
 47801  import TGLExt.OpticalTidalScreen
 47802  import TGLExt.AngularAreaObservability
 47803  import TGLExt.ChainVolumePositive
 47804  import TGLExt.QuarticClockTransport
 47805  import Mathlib.Analysis.Calculus.MeanValue
 47806  
 47807  set_option autoImplicit false
 47808  set_option maxHeartbeats 1600000
 47809  set_option maxRecDepth 4096
 47810  
 47811  namespace ChatgptAudit.Clock040
 47812  open Matrix TGLExt ChatgptAudit ChatgptAudit.Optical036 ChatgptAudit.Wave029
 47813  open ChatgptAudit.Screen015 ChatgptAudit.Angular034 ChatgptAudit.Cocycle030
 47814  open ChatgptAudit.Quartic037 ChatgptAudit.Thermal025
 47815  noncomputable section
 47816  
 47817  /-- The actual Levi-Civita spray vanishes at every point of the central ray,
 47818  including when its velocity is rescaled. -/
 47819  theorem central_spray_scaled_zero (a c u v : ℝ) :
 47820      sprayAcceleration (frameLeviCivita (waveSolder a c) (waveInverseSolder a c))
 47821        (centralNullCurve u) (v • centralNullDirection) = 0 := by
 47822    simp [sprayAcceleration, connectionAlong, central_curve_connection_zero]
 47823  
 47824  theorem reparametrized_null_position_derivative (tau v : ℝ → ℝ)
 47825      (h : ∀ t, HasDerivAt tau (v t) t) (t : ℝ) :
 47826      HasDerivAt (fun u => centralNullCurve (tau u)) (v t • centralNullDirection) t := by
 47827    simpa only [centralNullCurve] using (h t).smul_const centralNullDirection
 47828  
 47829  /-- With an actual derivative of the rescaled velocity, this is its covariant
 47830  acceleration in the connection used in 036. -/
 47831  theorem reparametrized_null_covariant_acceleration (a c : ℝ) (tau v dv : ℝ → ℝ)
 47832      (t : ℝ) :
 47833      dv t • centralNullDirection +
 47834        (connectionAlong (frameLeviCivita (waveSolder a c) (waveInverseSolder a c))
 47835          (centralNullCurve (tau t)) (v t • centralNullDirection)).mulVec
 47836            (v t • centralNullDirection) = dv t • centralNullDirection := by
 47837    simp [connectionAlong, central_curve_connection_zero]
 47838  
 47839  /-- Affineness is imposed on the same ray with its actual velocity derivative.
 47840  It is not an identification of a state parameter with an optical parameter. -/
 47841  theorem affine_null_clock_acceleration_zero (a c : ℝ) (tau v dv : ℝ → ℝ)
 47842      (hv : ∀ t, HasDerivAt v (dv t) t)
 47843      (hgeo : ∀ t, HasDerivAt (fun u => v u • centralNullDirection)
 47844        (sprayAcceleration (frameLeviCivita (waveSolder a c) (waveInverseSolder a c))
 47845          (centralNullCurve (tau t)) (v t • centralNullDirection)) t) (t : ℝ) :
 47846      dv t = 0 := by
 47847    have hd := (hv t).smul_const centralNullDirection
 47848    have he := hd.unique (hgeo t)
 47849    rw [central_spray_scaled_zero] at he
 47850    have hcoord := congrArg (fun x : Coordinate4 => x 0) he
 47851    norm_num [centralNullDirection] at hcoord
 47852    linarith
 47853  
 47854  /-- Global regular contract: both parameters describe the same affine ray for
 47855  all real parameters. Origin and initial velocity then determine the clock. -/
 47856  theorem normalized_affine_null_clock (a c : ℝ) (tau v dv : ℝ → ℝ)
 47857      (htau : ∀ t, HasDerivAt tau (v t) t)
 47858      (hv : ∀ t, HasDerivAt v (dv t) t)
 47859      (hgeo : ∀ t, HasDerivAt (fun u => v u • centralNullDirection)
 47860        (sprayAcceleration (frameLeviCivita (waveSolder a c) (waveInverseSolder a c))
 47861          (centralNullCurve (tau t)) (v t • centralNullDirection)) t)
 47862      (hzero : tau 0 = 0) (hone : v 0 = 1) (t : ℝ) : tau t = t := by
 47863    have hdv : ∀ u, dv u = 0 := affine_null_clock_acceleration_zero a c tau v dv hv hgeo
 47864    have hvzero : ∀ u, HasDerivAt v 0 u := by
 47865      intro u
 47866      simpa only [hdv u] using hv u
 47867    have hvone : ∀ u, v u = 1 := by
 47868      intro u
 47869      calc
 47870        v u = v 0 := is_const_of_deriv_eq_zero
 47871          (fun x => (hvzero x).differentiableAt) (fun x => (hvzero x).deriv) u 0
 47872        _ = 1 := hone
 47873    have hdifference : ∀ u, HasDerivAt (fun x => tau x - x) 0 u := by
 47874      intro u
 47875      have hh := (htau u).sub (hasDerivAt_id u)
 47876      rw [hvone u, sub_self] at hh
 47877      convert hh using 1
 47878      all_goals rfl
 47879    have he : tau t - t = tau 0 - 0 := is_const_of_deriv_eq_zero
 47880      (fun u => (hdifference u).differentiableAt) (fun u => (hdifference u).deriv) t 0
 47881    rw [hzero] at he
 47882    linarith
 47883  
 47884  /-- Local version on any open connected parameter interval containing zero.
 47885  Affineness is a condition throughout the interval, not merely an initial jet. -/
 47886  theorem normalized_affine_null_clock_on (a c : ℝ) (I : Set ℝ)
 47887      (hI : IsOpen I) (hconn : IsPreconnected I) (hmem : (0 : ℝ) ∈ I)
 47888      (tau v dv : ℝ → ℝ)
 47889      (htau : ∀ t ∈ I, HasDerivAt tau (v t) t)
 47890      (hv : ∀ t ∈ I, HasDerivAt v (dv t) t)
 47891      (hgeo : ∀ t ∈ I, HasDerivAt (fun u => v u • centralNullDirection)
 47892        (sprayAcceleration (frameLeviCivita (waveSolder a c) (waveInverseSolder a c))
 47893          (centralNullCurve (tau t)) (v t • centralNullDirection)) t)
 47894      (hzero : tau 0 = 0) (hone : v 0 = 1) : Set.EqOn tau (fun t => t) I := by
 47895    have hvzero : ∀ u ∈ I, HasDerivAt v 0 u := by
 47896      intro u hu
 47897      have he := ((hv u hu).smul_const centralNullDirection).unique (hgeo u hu)
 47898      rw [central_spray_scaled_zero] at he
 47899      have hcoord := congrArg (fun x : Coordinate4 => x 0) he
 47900      norm_num [centralNullDirection] at hcoord
 47901      have hdu : dv u = 0 := by linarith
 47902      simpa only [hdu] using hv u hu
 47903    have hvdiff : DifferentiableOn ℝ v I :=
 47904      fun u hu => (hvzero u hu).differentiableAt.differentiableWithinAt
 47905    have hvderiv : Set.EqOn (deriv v) 0 I := by
 47906      intro u hu
 47907      exact (hvzero u hu).deriv
 47908    have hvone : ∀ u ∈ I, v u = 1 := by
 47909      intro u hu
 47910      exact (hI.is_const_of_deriv_eq_zero hconn hvdiff hvderiv hu hmem).trans hone
 47911    have hdifference : ∀ u ∈ I, HasDerivAt (fun t => tau t - t) 0 u := by
 47912      intro u hu
 47913      have hh := (htau u hu).sub (hasDerivAt_id u)
 47914      rw [hvone u hu, sub_self] at hh
 47915      convert hh using 1
 47916      all_goals rfl
 47917    have hdiff : DifferentiableOn ℝ (fun t => tau t - t) I :=
 47918      fun u hu => (hdifference u hu).differentiableAt.differentiableWithinAt
 47919    have hderiv : Set.EqOn (deriv (fun t => tau t - t)) 0 I := by
 47920      intro u hu
 47921      exact (hdifference u hu).deriv
 47922    intro t ht
 47923    have he : tau t - t = tau 0 - 0 :=
 47924      hI.is_const_of_deriv_eq_zero hconn hdiff hderiv ht hmem
 47925    rw [hzero] at he
 47926    linarith
 47927  
 47928  /-- The cubic coefficient is zero under the preceding global affine contract.
 47929  The two initial conditions alone would not imply this conclusion. -/
````
