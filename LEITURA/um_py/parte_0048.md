<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 48 de 484 · reading edition, part 48 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 59.914 a 61.241 do um.py; bytes [3414883, 3485580) da fonte (o original exato desta faixa: `curl -L -r 3414883-3485579 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0047.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0049.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0048.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 59914  #print axioms gibbs_area_matching_iff_ricci
 59915  #print axioms gibbs_matching_produces_clausius
 59916  #print axioms einstein_from_gibbs_area_matching
 59917  end
 59918  end ChatgptAudit.Thermal024
 59919  ''',
 59920      "TGLExt/GibbsTilt.lean":
 59921  r'''-- ---------------------------------------------------------------------
 59922  -- PEDRA DA BANCADA CHATGPT — ENTREGA_024 (06/09/2026), transposta em 06/09/2026
 59923  -- Lote 024..026: a perturbacao de GIBBS realizada no mesmo Hilbert da torre (estado fiel,
 59924  --   normalizado, distinto da orbita modular; resposta quadratica; calor/fonte por normalizacao);
 59925  --   o LIMITE TERMICO: para perfil constante nao tracial a preparacao NAO tem limite em norma
 59926  --   (nao-Cauchy) e o acoplamento da torre e ilimitado; corte com escala escolhida; AFINIDADE:
 59927  --   criterio exato (Cauchy <=> afinidade-limite > 0), estado global no Hilbert original, fiel e
 59928  --   ciclico; perfil gradual (muda em infinitos sitios, ainda fiel). Estatuto [REAL / INPUT / OPEN]:
 59929  --   selecao fisica, area, H3 dinamico, dimensao/assinatura, globalizacao e a classificacao geral
 59930  --   dos estados normais (disjuncao) seguem INPUT/OPEN — a bancada NAO promoveu nao-Cauchy a teorema
 59931  --   geral de disjuncao nem importou Kakutani.
 59932  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100%; manifestos 202/206/220;
 59933  --   3/3 auditores da bancada exit 0; recompilacao INDEPENDENTE 22/22, axiomas no trio; guarda de
 59934  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 59935  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 59936  -- ---------------------------------------------------------------------
 59937  import TGLExt.CanonicalModularStationarity
 59938  
 59939  set_option autoImplicit false
 59940  set_option maxHeartbeats 10000000
 59941  namespace ChatgptAudit.Thermal024
 59942  open Matrix Filter Topology Set ChatgptAudit.Micro021
 59943  noncomputable section
 59944  variable {ι : Type} [Fintype ι] [Nonempty ι]
 59945  
 59946  def modularScore (p : ι → ℝ) (i : ι) : ℝ := -Real.log (p i)
 59947  def gibbsAtom (p : ι → ℝ) (s : ℝ) (i : ι) : ℝ := p i*Real.exp (-s*modularScore p i)
 59948  def gibbsPartition (p : ι → ℝ) (s : ℝ) : ℝ := ∑ i, gibbsAtom p s i
 59949  def gibbsWeights (p : ι → ℝ) (s : ℝ) (i : ι) : ℝ := gibbsAtom p s i/gibbsPartition p s
 59950  def gibbsMean (p : ι → ℝ) (s : ℝ) : ℝ := ∑ i, gibbsWeights p s i*modularScore p i
 59951  def gibbsTangent (p : ι → ℝ) (s : ℝ) (i : ι) : ℝ :=
 59952    gibbsWeights p s i*(gibbsMean p s-modularScore p i)
 59953  
 59954  omit [Fintype ι] [Nonempty ι] in
 59955  theorem gibbs_atom_positive (p : ι → ℝ) (hp : ∀ i, 0<p i) (s : ℝ) (i : ι) :
 59956      0<gibbsAtom p s i := mul_pos (hp i) (Real.exp_pos _)
 59957  
 59958  theorem gibbs_partition_positive (p : ι → ℝ) (hp : ∀ i, 0<p i) (s : ℝ) :
 59959      0<gibbsPartition p s := by
 59960    exact Finset.sum_pos (fun i _ => gibbs_atom_positive p hp s i) Finset.univ_nonempty
 59961  
 59962  theorem gibbs_weights_positive (p : ι → ℝ) (hp : ∀ i, 0<p i) (s : ℝ) (i : ι) :
 59963      0<gibbsWeights p s i :=
 59964    div_pos (gibbs_atom_positive p hp s i) (gibbs_partition_positive p hp s)
 59965  
 59966  theorem gibbs_weights_normalized (p : ι → ℝ) (hp : ∀ i, 0<p i) (s : ℝ) :
 59967      ∑ i, gibbsWeights p s i=1 := by
 59968    simp only [gibbsWeights,←Finset.sum_div]
 59969    exact div_self (ne_of_gt (gibbs_partition_positive p hp s))
 59970  
 59971  omit [Nonempty ι] in
 59972  theorem gibbs_partition_zero (p : ι → ℝ) (hs : ∑ i, p i=1) : gibbsPartition p 0=1 := by
 59973    simpa [gibbsPartition,gibbsAtom] using hs
 59974  
 59975  omit [Nonempty ι] in
 59976  theorem gibbs_weights_zero (p : ι → ℝ) (hs : ∑ i, p i=1) (i : ι) :
 59977      gibbsWeights p 0 i=p i := by
 59978    simp [gibbsWeights,gibbsAtom,gibbs_partition_zero p hs]
 59979  
 59980  omit [Fintype ι] [Nonempty ι] in
 59981  theorem gibbs_atom_derivative (p : ι → ℝ) (s : ℝ) (i : ι) :
 59982      HasDerivAt (fun t => gibbsAtom p t i) (-modularScore p i*gibbsAtom p s i) s := by
 59983    have hh := ((((hasDerivAt_id s).neg).mul_const (modularScore p i)).exp).const_mul (p i)
 59984    dsimp only [Pi.neg_apply,id_eq] at hh
 59985    convert hh using 1 <;> first | rfl | (unfold gibbsAtom; ring)
 59986  
 59987  omit [Nonempty ι] in
 59988  theorem gibbs_partition_derivative (p : ι → ℝ) (s : ℝ) :
 59989      HasDerivAt (gibbsPartition p) (∑ i, -modularScore p i*gibbsAtom p s i) s := by
 59990    have hh := HasDerivAt.sum (u := Finset.univ) (fun i _ => gibbs_atom_derivative p s i)
 59991    have he : (∑ i, fun t => gibbsAtom p t i)=gibbsPartition p := by
 59992      funext t
 59993      simp only [Finset.sum_apply,gibbsPartition]
 59994    rw [he] at hh
 59995    exact hh
 59996  
 59997  theorem gibbs_partition_rate (p : ι → ℝ) (hp : ∀ i, 0<p i) (s : ℝ) :
 59998      (∑ i, -modularScore p i*gibbsAtom p s i)= -gibbsPartition p s*gibbsMean p s := by
 59999    unfold gibbsMean gibbsWeights
 60000    rw [Finset.mul_sum]
 60001    apply Finset.sum_congr rfl
 60002    intro i _
 60003    field_simp [ne_of_gt (gibbs_partition_positive p hp s)]
 60004  
 60005  theorem gibbs_weights_derivative (p : ι → ℝ) (hp : ∀ i, 0<p i) (s : ℝ) (i : ι) :
 60006      HasDerivAt (fun t => gibbsWeights p t i) (gibbsTangent p s i) s := by
 60007    have hh := (gibbs_atom_derivative p s i).div (gibbs_partition_derivative p s)
 60008      (ne_of_gt (gibbs_partition_positive p hp s))
 60009    rw [gibbs_partition_rate p hp s] at hh
 60010    convert hh using 1 <;> try rfl
 60011    unfold gibbsTangent gibbsWeights
 60012    field_simp [ne_of_gt (gibbs_partition_positive p hp s)]
 60013    ring
 60014  
 60015  theorem gibbs_weights_continuous (p : ι → ℝ) (hp : ∀ i, 0<p i) (i : ι) :
 60016      Continuous (fun s => gibbsWeights p s i) :=
 60017    continuous_iff_continuousAt.mpr (fun s => (gibbs_weights_derivative p hp s i).continuousAt)
 60018  
 60019  theorem gibbs_mean_continuous (p : ι → ℝ) (hp : ∀ i, 0<p i) :
 60020      Continuous (gibbsMean p) := by
 60021    unfold gibbsMean
 60022    exact continuous_finsetSum _ (fun i _ => (gibbs_weights_continuous p hp i).mul continuous_const)
 60023  
 60024  theorem gibbs_tangent_continuous (p : ι → ℝ) (hp : ∀ i, 0<p i) (i : ι) :
 60025      Continuous (fun s => gibbsTangent p s i) := by
 60026    exact (gibbs_weights_continuous p hp i).mul ((gibbs_mean_continuous p hp).sub continuous_const)
 60027  
 60028  def gibbsStateCurve (p : ι → ℝ) (hp : ∀ i, 0<p i) (hs : ∑ i, p i=1) : DiagonalStateCurve p where
 60029    weights := gibbsWeights p
 60030    tangent := gibbsTangent p
 60031    at_zero := gibbs_weights_zero p hs
 60032    trace_one := gibbs_weights_normalized p hp
 60033    derivative_zero := gibbs_weights_derivative p hp 0
 60034    derivative_past := by
 60035      filter_upwards [] with s
 60036      exact gibbs_weights_derivative p hp s
 60037    tangent_continuous := fun i => (gibbs_tangent_continuous p hp i).continuousAt
 60038  
 60039  theorem gibbs_log_weights (p : ι → ℝ) (hp : ∀ i, 0<p i) (s : ℝ) (i : ι) :
 60040      Real.log (gibbsWeights p s i)= -(1+s)*modularScore p i-Real.log (gibbsPartition p s) := by
 60041    rw [gibbsWeights,Real.log_div (ne_of_gt (gibbs_atom_positive p hp s i))
 60042      (ne_of_gt (gibbs_partition_positive p hp s)),gibbsAtom,
 60043      Real.log_mul (ne_of_gt (hp i)) (Real.exp_ne_zero _),Real.log_exp]
 60044    unfold modularScore
 60045    ring
 60046  
 60047  #print axioms gibbs_atom_positive
 60048  #print axioms gibbs_partition_positive
 60049  #print axioms gibbs_weights_positive
 60050  #print axioms gibbs_weights_normalized
 60051  #print axioms gibbs_partition_zero
 60052  #print axioms gibbs_weights_zero
 60053  #print axioms gibbs_atom_derivative
 60054  #print axioms gibbs_partition_derivative
 60055  #print axioms gibbs_partition_rate
 60056  #print axioms gibbs_weights_derivative
 60057  #print axioms gibbs_weights_continuous
 60058  #print axioms gibbs_mean_continuous
 60059  #print axioms gibbs_tangent_continuous
 60060  #print axioms gibbsStateCurve
 60061  #print axioms gibbs_log_weights
 60062  end
 60063  end ChatgptAudit.Thermal024
 60064  ''',
 60065      "TGLExt/GibbsVarianceResponse.lean":
 60066  r'''-- ---------------------------------------------------------------------
 60067  -- PEDRA DA BANCADA CHATGPT — ENTREGA_024 (06/09/2026), transposta em 06/09/2026
 60068  -- Lote 024..026: a perturbacao de GIBBS realizada no mesmo Hilbert da torre (estado fiel,
 60069  --   normalizado, distinto da orbita modular; resposta quadratica; calor/fonte por normalizacao);
 60070  --   o LIMITE TERMICO: para perfil constante nao tracial a preparacao NAO tem limite em norma
 60071  --   (nao-Cauchy) e o acoplamento da torre e ilimitado; corte com escala escolhida; AFINIDADE:
 60072  --   criterio exato (Cauchy <=> afinidade-limite > 0), estado global no Hilbert original, fiel e
 60073  --   ciclico; perfil gradual (muda em infinitos sitios, ainda fiel). Estatuto [REAL / INPUT / OPEN]:
 60074  --   selecao fisica, area, H3 dinamico, dimensao/assinatura, globalizacao e a classificacao geral
 60075  --   dos estados normais (disjuncao) seguem INPUT/OPEN — a bancada NAO promoveu nao-Cauchy a teorema
 60076  --   geral de disjuncao nem importou Kakutani.
 60077  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100%; manifestos 202/206/220;
 60078  --   3/3 auditores da bancada exit 0; recompilacao INDEPENDENTE 22/22, axiomas no trio; guarda de
 60079  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 60080  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 60081  -- ---------------------------------------------------------------------
 60082  import TGLExt.GibbsTilt
 60083  
 60084  set_option autoImplicit false
 60085  set_option maxHeartbeats 10000000
 60086  namespace ChatgptAudit.Thermal024
 60087  open Matrix Filter Topology Set ChatgptAudit.Micro021
 60088  noncomputable section
 60089  variable {ι : Type} [Fintype ι]
 60090  
 60091  def modularMean (p : ι → ℝ) : ℝ := ∑ i, p i*modularScore p i
 60092  def modularVariance (p : ι → ℝ) : ℝ := ∑ i, p i*(modularScore p i-modularMean p)^2
 60093  
 60094  theorem gibbs_mean_zero (p : ι → ℝ) (hs : ∑ i, p i=1) :
 60095      gibbsMean p 0=modularMean p := by
 60096    simp only [gibbsMean,gibbs_weights_zero p hs,modularMean]
 60097  
 60098  theorem gibbs_tangent_zero (p : ι → ℝ) (hs : ∑ i, p i=1) (i : ι) :
 60099      gibbsTangent p 0 i=p i*(modularMean p-modularScore p i) := by
 60100    rw [gibbsTangent,gibbs_weights_zero p hs,gibbs_mean_zero p hs]
 60101  
 60102  theorem modular_variance_nonnegative (p : ι → ℝ) (hp : ∀ i, 0<p i) :
 60103      0 ≤ modularVariance p :=
 60104    Finset.sum_nonneg (fun i _ => mul_nonneg (le_of_lt (hp i)) (sq_nonneg _))
 60105  
 60106  theorem modular_variance_second_moment (p : ι → ℝ) (hs : ∑ i, p i=1) :
 60107      modularVariance p=(∑ i, p i*(modularScore p i)^2)-(modularMean p)^2 := by
 60108    calc
 60109      modularVariance p=∑ i, (p i*(modularScore p i)^2-
 60110          2*modularMean p*(p i*modularScore p i)+(modularMean p)^2*p i) := by
 60111        apply Finset.sum_congr rfl
 60112        intro i _
 60113        ring
 60114      _=(∑ i, p i*(modularScore p i)^2)-2*modularMean p*modularMean p+(modularMean p)^2 := by
 60115        rw [Finset.sum_add_distrib,Finset.sum_sub_distrib,←Finset.mul_sum,←Finset.mul_sum,hs,mul_one]
 60116        rfl
 60117      _=_ := by ring
 60118  
 60119  theorem modular_variance_zero_iff_centered (p : ι → ℝ) (hp : ∀ i, 0<p i) :
 60120      modularVariance p=0 ↔ ∀ i, modularScore p i=modularMean p := by
 60121    constructor
 60122    · intro hz i
 60123      by_contra hn
 60124      have hpos : 0<p i*(modularScore p i-modularMean p)^2 :=
 60125        mul_pos (hp i) (sq_pos_of_ne_zero (sub_ne_zero.mpr hn))
 60126      have hle : p i*(modularScore p i-modularMean p)^2 ≤ modularVariance p :=
 60127        Finset.single_le_sum (fun j _ => mul_nonneg (le_of_lt (hp j))
 60128          (sq_nonneg (modularScore p j-modularMean p))) (Finset.mem_univ i)
 60129      rw [hz] at hle
 60130      linarith
 60131    · intro hh
 60132      simp [modularVariance,hh]
 60133  
 60134  theorem modular_variance_zero_iff_tracial (p : ι → ℝ) (hp : ∀ i, 0<p i) (hs : ∑ i, p i=1) :
 60135      modularVariance p=0 ↔ ∀ i j, p i=p j := by
 60136    rw [modular_variance_zero_iff_centered p hp]
 60137    constructor
 60138    · intro hh i j
 60139      apply Real.log_injOn_pos (hp i) (hp j)
 60140      have he := (hh i).trans (hh j).symm
 60141      unfold modularScore at he
 60142      linarith only [he]
 60143    · intro hh i
 60144      have hmean : modularMean p=modularScore p i := by
 60145        unfold modularMean
 60146        have he : ∀ j, modularScore p j=modularScore p i := fun j => congrArg (fun a => -Real.log a) (hh j i)
 60147        simp only [he,←Finset.sum_mul,hs,one_mul]
 60148      exact hmean.symm
 60149  
 60150  theorem modular_variance_positive (p : ι → ℝ) (hp : ∀ i, 0<p i) (hs : ∑ i, p i=1)
 60151      (hn : ∃ i j, p i≠p j) : 0 < modularVariance p := by
 60152    have hne : modularVariance p≠0 := by
 60153      intro hz
 60154      obtain ⟨i,j,hij⟩ := hn
 60155      exact hij ((modular_variance_zero_iff_tracial p hp hs).mp hz i j)
 60156    exact lt_of_le_of_ne (modular_variance_nonnegative p hp) (Ne.symm hne)
 60157  
 60158  theorem gibbs_tangent_modular_coefficient (p : ι → ℝ) (hs : ∑ i, p i=1) :
 60159      (∑ i, gibbsTangent p 0 i*modularScore p i)= -modularVariance p := by
 60160    rw [modular_variance_second_moment p hs]
 60161    calc
 60162      (∑ i, gibbsTangent p 0 i*modularScore p i)=
 60163          ∑ i, (modularMean p*(p i*modularScore p i)-p i*(modularScore p i)^2) := by
 60164        apply Finset.sum_congr rfl
 60165        intro i _
 60166        rw [gibbs_tangent_zero p hs]
 60167        ring
 60168      _=modularMean p*modularMean p-(∑ i, p i*(modularScore p i)^2) := by
 60169        rw [Finset.sum_sub_distrib,←Finset.mul_sum]
 60170        rfl
 60171      _=_ := by ring
 60172  
 60173  variable [Nonempty ι]
 60174  
 60175  theorem gibbs_modular_increment_derivative_zero (p : ι → ℝ) (hp : ∀ i, 0<p i) (hs : ∑ i, p i=1) :
 60176      HasDerivAt (fun s => modularIncrement p (gibbsWeights p s)) (-modularVariance p) 0 := by
 60177    have hh := HasDerivAt.sum (u := Finset.univ)
 60178      (fun i _ => ((gibbs_weights_derivative p hp 0 i).sub_const (p i)).mul_const (modularScore p i))
 60179    rw [gibbs_tangent_modular_coefficient p hs] at hh
 60180    have he : (∑ i, fun s => (gibbsWeights p s i-p i)*modularScore p i)=
 60181        (fun s => modularIncrement p (gibbsWeights p s)) := by
 60182      funext s
 60183      simp only [Finset.sum_apply,modularIncrement,modularScore]
 60184    rw [he] at hh
 60185    exact hh
 60186  
 60187  theorem gibbs_entropy_derivative_zero (p : ι → ℝ) (hp : ∀ i, 0<p i) (hs : ∑ i, p i=1) :
 60188      HasDerivAt (fun s => finiteEntropy (gibbsWeights p s)) (-modularVariance p) 0 := by
 60189    have hK := gibbs_modular_increment_derivative_zero p hp hs
 60190    have hD := relative_curve_derivative_zero (gibbsStateCurve p hp hs) hp
 60191    have hd := hK.sub hD
 60192    have he : (fun s => modularIncrement p (gibbsWeights p s)-diagonalRelativeEntropy (gibbsWeights p s) p)=
 60193        (fun s => finiteEntropy (gibbsWeights p s)-finiteEntropy p) := by
 60194      funext s
 60195      rw [relative_entropy_identity]
 60196      ring
 60197    change HasDerivAt (fun s => modularIncrement p (gibbsWeights p s)-
 60198      diagonalRelativeEntropy (gibbsWeights p s) p) (-modularVariance p-0) 0 at hd
 60199    rw [he,sub_zero] at hd
 60200    simpa only [sub_add_cancel] using hd.add_const (finiteEntropy p)
 60201  
 60202  omit [Nonempty ι] in
 60203  theorem gibbs_fisher_is_modular_variance (p : ι → ℝ) (hp : ∀ i, 0<p i) (hs : ∑ i, p i=1) :
 60204      diagonalFisher p (gibbsTangent p 0)=modularVariance p := by
 60205    unfold diagonalFisher modularVariance
 60206    apply Finset.sum_congr rfl
 60207    intro i _
 60208    rw [gibbs_tangent_zero p hs]
 60209    field_simp [ne_of_gt (hp i)]
 60210    ring
 60211  
 60212  theorem gibbs_relative_entropy_quadratic (p : ι → ℝ) (hp : ∀ i, 0<p i) (hs : ∑ i, p i=1) :
 60213      Tendsto (fun s => diagonalRelativeEntropy (gibbsWeights p s) p/s^2)
 60214        (𝓝[<] 0) (𝓝 (modularVariance p/2)) := by
 60215    have hh := relative_entropy_curve_quadratic_limit (gibbsStateCurve p hp hs) hp
 60216    change Tendsto (fun s => diagonalRelativeEntropy (gibbsWeights p s) p/s^2)
 60217      (𝓝[<] 0) (𝓝 (diagonalFisher p (gibbsTangent p 0)/2)) at hh
 60218    rwa [gibbs_fisher_is_modular_variance p hp hs] at hh
 60219  
 60220  #print axioms gibbs_mean_zero
 60221  #print axioms gibbs_tangent_zero
 60222  #print axioms modular_variance_nonnegative
 60223  #print axioms modular_variance_second_moment
 60224  #print axioms modular_variance_zero_iff_centered
 60225  #print axioms modular_variance_zero_iff_tracial
 60226  #print axioms modular_variance_positive
 60227  #print axioms gibbs_tangent_modular_coefficient
 60228  #print axioms gibbs_modular_increment_derivative_zero
 60229  #print axioms gibbs_entropy_derivative_zero
 60230  #print axioms gibbs_fisher_is_modular_variance
 60231  #print axioms gibbs_relative_entropy_quadratic
 60232  end
 60233  end ChatgptAudit.Thermal024
 60234  ''',
 60235      "TGLExt/QuadraticGibbsCurve.lean":
 60236  r'''-- ---------------------------------------------------------------------
 60237  -- PEDRA DA BANCADA CHATGPT — ENTREGA_024 (06/09/2026), transposta em 06/09/2026
 60238  -- Lote 024..026: a perturbacao de GIBBS realizada no mesmo Hilbert da torre (estado fiel,
 60239  --   normalizado, distinto da orbita modular; resposta quadratica; calor/fonte por normalizacao);
 60240  --   o LIMITE TERMICO: para perfil constante nao tracial a preparacao NAO tem limite em norma
 60241  --   (nao-Cauchy) e o acoplamento da torre e ilimitado; corte com escala escolhida; AFINIDADE:
 60242  --   criterio exato (Cauchy <=> afinidade-limite > 0), estado global no Hilbert original, fiel e
 60243  --   ciclico; perfil gradual (muda em infinitos sitios, ainda fiel). Estatuto [REAL / INPUT / OPEN]:
 60244  --   selecao fisica, area, H3 dinamico, dimensao/assinatura, globalizacao e a classificacao geral
 60245  --   dos estados normais (disjuncao) seguem INPUT/OPEN — a bancada NAO promoveu nao-Cauchy a teorema
 60246  --   geral de disjuncao nem importou Kakutani.
 60247  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100%; manifestos 202/206/220;
 60248  --   3/3 auditores da bancada exit 0; recompilacao INDEPENDENTE 22/22, axiomas no trio; guarda de
 60249  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 60250  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 60251  -- ---------------------------------------------------------------------
 60252  import TGLExt.GibbsVarianceResponse
 60253  
 60254  set_option autoImplicit false
 60255  set_option maxHeartbeats 10000000
 60256  namespace ChatgptAudit.Thermal024
 60257  open Matrix Filter Topology Set ChatgptAudit.Micro021
 60258  noncomputable section
 60259  
 60260  theorem quadratic_reparameterization_limit (f : ℝ → ℝ) (derivative frequency : ℝ)
 60261      (hf : HasDerivAt f derivative 0) :
 60262      Tendsto (fun t => (f ((frequency*t)^2)-f 0)/t^2) (𝓝[<] 0) (𝓝 (frequency^2*derivative)) := by
 60263    by_cases hz : frequency=0
 60264    · subst frequency
 60265      simp only [zero_mul,zero_pow (by decide : 2≠0),sub_self,zero_div]
 60266      exact tendsto_const_nhds
 60267    have hc : Tendsto (fun t : ℝ => (frequency*t)^2) (𝓝[<] 0) (𝓝 0) := by
 60268      have hh : ContinuousAt (fun t : ℝ => (frequency*t)^2) 0 := by fun_prop
 60269      simpa only [mul_zero,zero_pow (by decide : 2≠0)] using hh.tendsto.mono_left nhdsWithin_le_nhds
 60270    have hn : Tendsto (fun t : ℝ => (frequency*t)^2) (𝓝[<] 0) (𝓝[≠] 0) := by
 60271      apply tendsto_nhdsWithin_iff.mpr
 60272      refine ⟨hc,?_⟩
 60273      filter_upwards [self_mem_nhdsWithin] with t ht
 60274      change (frequency*t)^2≠0
 60275      exact pow_ne_zero 2 (mul_ne_zero hz (ne_of_lt ht))
 60276    have hs : Tendsto (fun s => (f s-f 0)/s) (𝓝[≠] 0) (𝓝 derivative) := by
 60277      simpa only [zero_add,smul_eq_mul,div_eq_mul_inv,mul_comm] using hf.tendsto_slope_zero
 60278    have hl := (hs.comp hn).mul_const (frequency^2)
 60279    have he : (fun t => (f ((frequency*t)^2)-f 0)/t^2)=ᶠ[𝓝[<] (0:ℝ)]
 60280        (fun t => ((f ((frequency*t)^2)-f 0)/(frequency*t)^2)*frequency^2) := by
 60281      filter_upwards [self_mem_nhdsWithin] with t ht
 60282      have ht0 : t≠0 := ne_of_lt ht
 60283      field_simp [hz,ht0]
 60284    simpa only [mul_comm] using hl.congr' he.symm
 60285  
 60286  theorem quadratic_parameter_derivative (frequency t : ℝ) :
 60287      HasDerivAt (fun s : ℝ => (frequency*s)^2) (2*frequency^2*t) t := by
 60288    have hh := ((hasDerivAt_id t).const_mul frequency).pow 2
 60289    convert hh using 1 <;> first | rfl | (simp only [id_eq]; ring)
 60290  
 60291  variable {ι : Type} [Fintype ι] [Nonempty ι]
 60292  
 60293  def quadraticGibbsWeights (p : ι → ℝ) (frequency t : ℝ) : ι → ℝ :=
 60294    gibbsWeights p ((frequency*t)^2)
 60295  
 60296  def quadraticGibbsTangent (p : ι → ℝ) (frequency t : ℝ) (i : ι) : ℝ :=
 60297    gibbsTangent p ((frequency*t)^2) i*(2*frequency^2*t)
 60298  
 60299  theorem quadratic_gibbs_derivative (p : ι → ℝ) (hp : ∀ i, 0<p i) (frequency t : ℝ) (i : ι) :
 60300      HasDerivAt (fun s => quadraticGibbsWeights p frequency s i) (quadraticGibbsTangent p frequency t i) t := by
 60301    simpa only [quadraticGibbsWeights,quadraticGibbsTangent,Function.comp_def] using
 60302      (gibbs_weights_derivative p hp ((frequency*t)^2) i).comp t (quadratic_parameter_derivative frequency t)
 60303  
 60304  theorem quadratic_gibbs_tangent_continuous (p : ι → ℝ) (hp : ∀ i, 0<p i) (frequency : ℝ) (i : ι) :
 60305      Continuous (fun t => quadraticGibbsTangent p frequency t i) :=
 60306    ((gibbs_tangent_continuous p hp i).comp (by fun_prop)).mul (by fun_prop)
 60307  
 60308  def quadraticGibbsCurve (p : ι → ℝ) (hp : ∀ i, 0<p i) (hs : ∑ i, p i=1) (frequency : ℝ) :
 60309      DiagonalStateCurve p where
 60310    weights := quadraticGibbsWeights p frequency
 60311    tangent := quadraticGibbsTangent p frequency
 60312    at_zero := by
 60313      intro i
 60314      simpa only [quadraticGibbsWeights,mul_zero,zero_pow (by decide : 2≠0)] using gibbs_weights_zero p hs i
 60315    trace_one := fun t => gibbs_weights_normalized p hp ((frequency*t)^2)
 60316    derivative_zero := quadratic_gibbs_derivative p hp frequency 0
 60317    derivative_past := by
 60318      filter_upwards [] with t
 60319      exact quadratic_gibbs_derivative p hp frequency t
 60320    tangent_continuous := fun i => (quadratic_gibbs_tangent_continuous p hp frequency i).continuousAt
 60321  
 60322  theorem quadratic_gibbs_positive (p : ι → ℝ) (hp : ∀ i, 0<p i) (frequency t : ℝ) (i : ι) :
 60323      0<quadraticGibbsWeights p frequency t i := gibbs_weights_positive p hp _ i
 60324  
 60325  theorem quadratic_gibbs_tangent_zero (p : ι → ℝ) (hp : ∀ i, 0<p i) (hs : ∑ i, p i=1) (frequency : ℝ) :
 60326      (quadraticGibbsCurve p hp hs frequency).tangent 0=0 := by
 60327    ext i
 60328    simp [quadraticGibbsCurve,quadraticGibbsTangent]
 60329  
 60330  theorem quadratic_gibbs_relative_entropy_zero (p : ι → ℝ) (hp : ∀ i, 0<p i) (hs : ∑ i, p i=1) (frequency : ℝ) :
 60331      Tendsto (fun t => diagonalRelativeEntropy (quadraticGibbsWeights p frequency t) p/t^2)
 60332        (𝓝[<] 0) (𝓝 0) :=
 60333    (relative_entropy_quadratic_zero_iff (quadraticGibbsCurve p hp hs frequency) hp).mpr
 60334      (quadratic_gibbs_tangent_zero p hp hs frequency)
 60335  
 60336  theorem quadratic_gibbs_modular_limit (p : ι → ℝ) (hp : ∀ i, 0<p i) (hs : ∑ i, p i=1) (frequency : ℝ) :
 60337      Tendsto (fun t => modularIncrement p (quadraticGibbsWeights p frequency t)/t^2)
 60338        (𝓝[<] 0) (𝓝 (-frequency^2*modularVariance p)) := by
 60339    have hh := quadratic_reparameterization_limit (fun s => modularIncrement p (gibbsWeights p s))
 60340      (-modularVariance p) frequency (gibbs_modular_increment_derivative_zero p hp hs)
 60341    have h0 : gibbsWeights p 0=p := funext (gibbs_weights_zero p hs)
 60342    simpa only [quadraticGibbsWeights,h0,modular_increment_self,sub_zero,mul_neg,neg_mul] using hh
 60343  
 60344  theorem quadratic_gibbs_entropy_limit (p : ι → ℝ) (hp : ∀ i, 0<p i) (hs : ∑ i, p i=1) (frequency : ℝ) :
 60345      Tendsto (fun t => (finiteEntropy (quadraticGibbsWeights p frequency t)-finiteEntropy p)/t^2)
 60346        (𝓝[<] 0) (𝓝 (-frequency^2*modularVariance p)) := by
 60347    have hh := quadratic_reparameterization_limit (fun s => finiteEntropy (gibbsWeights p s))
 60348      (-modularVariance p) frequency (gibbs_entropy_derivative_zero p hp hs)
 60349    have h0 : gibbsWeights p 0=p := funext (gibbs_weights_zero p hs)
 60350    simpa only [quadraticGibbsWeights,h0,mul_neg,neg_mul] using hh
 60351  
 60352  #print axioms quadratic_reparameterization_limit
 60353  #print axioms quadratic_parameter_derivative
 60354  #print axioms quadratic_gibbs_derivative
 60355  #print axioms quadratic_gibbs_tangent_continuous
 60356  #print axioms quadraticGibbsCurve
 60357  #print axioms quadratic_gibbs_positive
 60358  #print axioms quadratic_gibbs_tangent_zero
 60359  #print axioms quadratic_gibbs_relative_entropy_zero
 60360  #print axioms quadratic_gibbs_modular_limit
 60361  #print axioms quadratic_gibbs_entropy_limit
 60362  end
 60363  end ChatgptAudit.Thermal024
 60364  ''',
 60365      "TGLExt/TowerGibbsPerturbation.lean":
 60366  r'''-- ---------------------------------------------------------------------
 60367  -- PEDRA DA BANCADA CHATGPT — ENTREGA_024 (06/09/2026), transposta em 06/09/2026
 60368  -- Lote 024..026: a perturbacao de GIBBS realizada no mesmo Hilbert da torre (estado fiel,
 60369  --   normalizado, distinto da orbita modular; resposta quadratica; calor/fonte por normalizacao);
 60370  --   o LIMITE TERMICO: para perfil constante nao tracial a preparacao NAO tem limite em norma
 60371  --   (nao-Cauchy) e o acoplamento da torre e ilimitado; corte com escala escolhida; AFINIDADE:
 60372  --   criterio exato (Cauchy <=> afinidade-limite > 0), estado global no Hilbert original, fiel e
 60373  --   ciclico; perfil gradual (muda em infinitos sitios, ainda fiel). Estatuto [REAL / INPUT / OPEN]:
 60374  --   selecao fisica, area, H3 dinamico, dimensao/assinatura, globalizacao e a classificacao geral
 60375  --   dos estados normais (disjuncao) seguem INPUT/OPEN — a bancada NAO promoveu nao-Cauchy a teorema
 60376  --   geral de disjuncao nem importou Kakutani.
 60377  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100%; manifestos 202/206/220;
 60378  --   3/3 auditores da bancada exit 0; recompilacao INDEPENDENTE 22/22, axiomas no trio; guarda de
 60379  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 60380  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 60381  -- ---------------------------------------------------------------------
 60382  import TGLExt.QuadraticGibbsCurve
 60383  
 60384  set_option autoImplicit false
 60385  set_option maxHeartbeats 12000000
 60386  namespace ChatgptAudit.Thermal024
 60387  open Matrix Filter Topology Set TGLExt ChatgptAudit.Micro021
 60388  open scoped ComplexOrder
 60389  noncomputable section
 60390  variable {ι : Type} [Fintype ι] [DecidableEq ι] [Nonempty ι]
 60391  
 60392  def gibbsFilter (p : ι → ℝ) (s : ℝ) : Matrix ι ι ℂ :=
 60393    Matrix.diagonal (fun i => (Real.sqrt (gibbsWeights p s i/p i) : ℂ))
 60394  
 60395  def gibbsFilterInverse (p : ι → ℝ) (s : ℝ) : Matrix ι ι ℂ :=
 60396    Matrix.diagonal (fun i => ((Real.sqrt (gibbsWeights p s i/p i) : ℂ))⁻¹)
 60397  
 60398  theorem gibbs_filter_positive (p : ι → ℝ) (hp : ∀ i, 0<p i) (s : ℝ) :
 60399      (gibbsFilter p s).PosDef := by
 60400    rw [gibbsFilter,Matrix.posDef_diagonal_iff]
 60401    intro i
 60402    exact Complex.zero_lt_real.mpr (Real.sqrt_pos.mpr (div_pos (gibbs_weights_positive p hp s i) (hp i)))
 60403  
 60404  omit [Nonempty ι] in
 60405  theorem gibbs_filter_self_adjoint (p : ι → ℝ) (s : ℝ) : (gibbsFilter p s)ᴴ=gibbsFilter p s := by
 60406    ext i j
 60407    by_cases hij : i=j
 60408    · subst j
 60409      simp [gibbsFilter]
 60410    · simp [gibbsFilter,Matrix.conjTranspose_apply,Matrix.diagonal_apply_ne _ hij,
 60411        Matrix.diagonal_apply_ne _ (Ne.symm hij)]
 60412  
 60413  theorem gibbs_filter_inverse (p : ι → ℝ) (hp : ∀ i, 0<p i) (s : ℝ) :
 60414      gibbsFilter p s*gibbsFilterInverse p s=1 := by
 60415    rw [gibbsFilter,gibbsFilterInverse,Matrix.diagonal_mul_diagonal]
 60416    ext i j
 60417    by_cases hij : i=j
 60418    · subst j
 60419      have hn : (Real.sqrt (gibbsWeights p s i/p i):ℂ)≠0 := by
 60420        exact_mod_cast ne_of_gt (Real.sqrt_pos.mpr (div_pos (gibbs_weights_positive p hp s i) (hp i)))
 60421      simp [hn]
 60422    · simp [Matrix.diagonal_apply_ne _ hij,Matrix.one_apply_ne hij]
 60423  
 60424  omit [DecidableEq ι] in
 60425  theorem gibbs_filter_weighted_square (p : ι → ℝ) (hp : ∀ i, 0<p i) (s : ℝ) (i : ι) :
 60426      p i*(Real.sqrt (gibbsWeights p s i/p i))^2=gibbsWeights p s i := by
 60427    rw [Real.sq_sqrt (le_of_lt (div_pos (gibbs_weights_positive p hp s i) (hp i)))]
 60428    field_simp [ne_of_gt (hp i)]
 60429  
 60430  theorem gibbs_filter_local_state (p : ι → ℝ) (hp : ∀ i, 0<p i) (s : ℝ) (a : Matrix ι ι ℂ) :
 60431      (∑ i, (p i:ℂ)*((gibbsFilter p s)ᴴ*a*gibbsFilter p s) i i)=
 60432        ∑ i, (gibbsWeights p s i:ℂ)*a i i := by
 60433    rw [gibbs_filter_self_adjoint]
 60434    apply Finset.sum_congr rfl
 60435    intro i _
 60436    have hc : (p i:ℂ)*(Real.sqrt (gibbsWeights p s i/p i):ℂ)^2=(gibbsWeights p s i:ℂ) := by
 60437      exact_mod_cast gibbs_filter_weighted_square p hp s i
 60438    simp only [gibbsFilter,Matrix.diagonal_mul,Matrix.mul_diagonal]
 60439    calc
 60440      (p i:ℂ)*((Real.sqrt (gibbsWeights p s i/p i):ℂ)*a i i*
 60441          (Real.sqrt (gibbsWeights p s i/p i):ℂ))=
 60442        ((p i:ℂ)*(Real.sqrt (gibbsWeights p s i/p i):ℂ)^2)*a i i := by ring
 60443      _=_ := by rw [hc]
 60444  
 60445  def towerGibbsVector (P : SiteProfile) (N : ℕ) (s : ℝ) : TowerHilbert P :=
 60446    towerPi P (gibbsFilter (towerW P N) s) (hOmega P)
 60447  
 60448  def towerGibbsState (P : SiteProfile) (N : ℕ) (s : ℝ)
 60449      (A : TowerHilbert P →L[ℂ] TowerHilbert P) : ℂ :=
 60450    inner ℂ (towerGibbsVector P N s) (A (towerGibbsVector P N s))
 60451  
 60452  theorem tower_gibbs_sandwich (P : SiteProfile) (N : ℕ) (s : ℝ)
 60453      (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 60454      towerGibbsState P N s A=
 60455        omegaState P (star (towerPi P (gibbsFilter (towerW P N) s))*A*
 60456          towerPi P (gibbsFilter (towerW P N) s)) := by
 60457    unfold towerGibbsState towerGibbsVector omegaState
 60458    change inner ℂ _ _=inner ℂ (hOmega P)
 60459      (ContinuousLinearMap.adjoint (towerPi P (gibbsFilter (towerW P N) s))
 60460        (A (towerPi P (gibbsFilter (towerW P N) s) (hOmega P))))
 60461    rw [ContinuousLinearMap.adjoint_inner_right]
 60462  
 60463  theorem tower_gibbs_local_state (P : SiteProfile) (N : ℕ) (s : ℝ)
 60464      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 60465      towerGibbsState P N s (towerPi P a)=∑ i, (gibbsWeights (towerW P N) s i:ℂ)*a i i := by
 60466    rw [tower_gibbs_sandwich]
 60467    change omegaState P
 60468      ((ContinuousLinearMap.adjoint (towerPi P (gibbsFilter (towerW P N) s)))*towerPi P a*
 60469        towerPi P (gibbsFilter (towerW P N) s))=_
 60470    rw [←towerPi_star,←towerPi_mul,←towerPi_mul,omegaState_pi]
 60471    exact gibbs_filter_local_state (towerW P N) (towerW_pos P N) s a
 60472  
 60473  theorem tower_gibbs_state_one (P : SiteProfile) (N : ℕ) (s : ℝ) :
 60474      towerGibbsState P N s 1=1 := by
 60475    rw [←towerPi_one (P := P) N,tower_gibbs_local_state]
 60476    simp only [Matrix.one_apply_eq,mul_one,←Complex.ofReal_sum,gibbs_weights_normalized _ (towerW_pos P N),
 60477      Complex.ofReal_one]
 60478  
 60479  theorem tower_gibbs_vector_norm (P : SiteProfile) (N : ℕ) (s : ℝ) :
 60480      ‖towerGibbsVector P N s‖=1 := by
 60481    have hh := tower_gibbs_state_one P N s
 60482    change inner ℂ (towerGibbsVector P N s) (towerGibbsVector P N s)=1 at hh
 60483    have hreal : ‖towerGibbsVector P N s‖^2=1 := by
 60484      rw [norm_sq_eq_re_inner (𝕜 := ℂ),hh]
 60485      rfl
 60486    nlinarith [norm_nonneg (towerGibbsVector P N s)]
 60487  
 60488  theorem tower_gibbs_square_value (P : SiteProfile) (N : ℕ) (s : ℝ)
 60489      (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 60490      towerGibbsState P N s (star A*A)=
 60491        inner ℂ (A (towerGibbsVector P N s)) (A (towerGibbsVector P N s)) := by
 60492    change inner ℂ (towerGibbsVector P N s)
 60493      (ContinuousLinearMap.adjoint A (A (towerGibbsVector P N s)))=_
 60494    rw [ContinuousLinearMap.adjoint_inner_right]
 60495  
 60496  theorem tower_gibbs_state_positive (P : SiteProfile) (N : ℕ) (s : ℝ)
 60497      (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 60498      0 ≤ (towerGibbsState P N s (star A*A)).re := by
 60499    rw [tower_gibbs_square_value]
 60500    exact inner_self_nonneg (𝕜 := ℂ)
 60501  
 60502  theorem tower_gibbs_vector_separating (P : SiteProfile) (N : ℕ) (s : ℝ)
 60503      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A∈theFactorObject P)
 60504      (hz : A (towerGibbsVector P N s)=0) : A=0 := by
 60505    let F := towerPi P (gibbsFilter (towerW P N) s)
 60506    let R := towerPi P (gibbsFilterInverse (towerW P N) s)
 60507    have hF : F∈theFactorObject P := towerPi_mem_factor _
 60508    have hAF : A*F=0 := factor_omega_separating ((theFactorObject P).mul_mem hA hF) hz
 60509    have hFR : F*R=1 := by
 60510      rw [←towerPi_mul,gibbs_filter_inverse _ (towerW_pos P N),towerPi_one]
 60511    calc
 60512      A=A*(F*R) := by rw [hFR,mul_one]
 60513      _=(A*F)*R := (mul_assoc _ _ _).symm
 60514      _=0 := by rw [hAF,zero_mul]
 60515  
 60516  theorem tower_gibbs_state_faithful (P : SiteProfile) (N : ℕ) (s : ℝ)
 60517      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A∈theFactorObject P)
 60518      (hz : towerGibbsState P N s (star A*A)=0) : A=0 := by
 60519    rw [tower_gibbs_square_value] at hz
 60520    exact tower_gibbs_vector_separating P N s A hA (inner_self_eq_zero.mp hz)
 60521  
 60522  theorem tower_gibbs_state_seqWOT (P : SiteProfile) (N : ℕ) (s : ℝ) :
 60523      SeqWOTContinuous (theFactorObject P) (towerGibbsState P N s) := by
 60524    intro T Tinf C _ _ _ hWOT
 60525    exact hWOT (towerGibbsVector P N s) (towerGibbsVector P N s)
 60526  
 60527  theorem tower_gibbs_inclusion_coherent (P : SiteProfile) (N : ℕ) (s : ℝ)
 60528      {L M : ℕ} (hLM : L≤M) (a : Matrix (chainIdx L) (chainIdx L) ℂ) :
 60529      towerGibbsState P N s (towerPi P (tPush hLM a))=towerGibbsState P N s (towerPi P a) := by
 60530    rw [towerPi_compat]
 60531  
 60532  theorem tower_gibbs_local_generator (P : SiteProfile) (N : ℕ) (s : ℝ) :
 60533      towerGibbsState P N s (towerPi P (diagonalModularGenerator (towerW P N)))=
 60534        (gibbsMean (towerW P N) s:ℂ) := by
 60535    rw [tower_gibbs_local_state]
 60536    simp only [diagonalModularGenerator,Matrix.diagonal_apply_eq,gibbsMean,modularScore,
 60537      Complex.ofReal_sum,Complex.ofReal_mul]
 60538  
 60539  
 60540  omit [Nonempty ι] in
 60541  theorem gibbs_filter_zero (p : ι → ℝ) (hp : ∀ i, 0<p i) (hs : ∑ i, p i=1) :
 60542      gibbsFilter p 0=1 := by
 60543    ext i j
 60544    by_cases hij : i=j
 60545    · subst j
 60546      simp [gibbsFilter,gibbs_weights_zero p hs,ne_of_gt (hp i)]
 60547    · simp [gibbsFilter,Matrix.diagonal_apply_ne _ hij,Matrix.one_apply_ne hij]
 60548  
 60549  theorem tower_gibbs_state_zero (P : SiteProfile) (N : ℕ)
 60550      (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 60551      towerGibbsState P N 0 A=omegaState P A := by
 60552    unfold towerGibbsState towerGibbsVector
 60553    rw [gibbs_filter_zero _ (towerW_pos P N) (towerW_sum P N),towerPi_one]
 60554    rfl
 60555  
 60556  theorem tower_gibbs_local_projection (P : SiteProfile) (N : ℕ) (s : ℝ) (i : chainIdx N) :
 60557      towerGibbsState P N s (towerPi P (Matrix.diagonal (Pi.single i (1:ℂ))))=
 60558        (gibbsWeights (towerW P N) s i:ℂ) := by
 60559    rw [tower_gibbs_local_state]
 60560    simp [Pi.single_apply]
 60561  
 60562  
 60563  theorem tower_gibbs_state_add (P : SiteProfile) (N : ℕ) (s : ℝ)
 60564      (A B : TowerHilbert P →L[ℂ] TowerHilbert P) :
 60565      towerGibbsState P N s (A+B)=towerGibbsState P N s A+towerGibbsState P N s B := by
 60566    simp [towerGibbsState,inner_add_right]
 60567  
 60568  theorem tower_gibbs_state_smul (P : SiteProfile) (N : ℕ) (s : ℝ)
 60569      (c : ℂ) (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 60570      towerGibbsState P N s (c • A)=c*towerGibbsState P N s A := by
 60571    simp [towerGibbsState,inner_smul_right]
 60572  
 60573  theorem tower_gibbs_state_square_nonnegative (P : SiteProfile) (N : ℕ) (s : ℝ)
 60574      (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 60575      0 ≤ towerGibbsState P N s (star A*A) := by
 60576    rw [tower_gibbs_square_value,inner_self_eq_norm_sq_to_K]
 60577    positivity
 60578  
 60579  #print axioms tower_gibbs_state_add
 60580  #print axioms tower_gibbs_state_smul
 60581  #print axioms tower_gibbs_state_square_nonnegative
 60582  #print axioms gibbs_filter_zero
 60583  #print axioms tower_gibbs_state_zero
 60584  #print axioms tower_gibbs_local_projection
 60585  #print axioms gibbs_filter_positive
 60586  #print axioms gibbs_filter_self_adjoint
 60587  #print axioms gibbs_filter_inverse
 60588  #print axioms gibbs_filter_weighted_square
 60589  #print axioms gibbs_filter_local_state
 60590  #print axioms tower_gibbs_sandwich
 60591  #print axioms tower_gibbs_local_state
 60592  #print axioms tower_gibbs_state_one
 60593  #print axioms tower_gibbs_vector_norm
 60594  #print axioms tower_gibbs_square_value
 60595  #print axioms tower_gibbs_state_positive
 60596  #print axioms tower_gibbs_vector_separating
 60597  #print axioms tower_gibbs_state_faithful
 60598  #print axioms tower_gibbs_state_seqWOT
 60599  #print axioms tower_gibbs_inclusion_coherent
 60600  #print axioms tower_gibbs_local_generator
 60601  end
 60602  end ChatgptAudit.Thermal024
 60603  ''',
 60604      "TGLExt/GibbsAffinity.lean":
 60605  r'''-- ---------------------------------------------------------------------
 60606  -- PEDRA DA BANCADA CHATGPT — ENTREGA_025 (06/09/2026), transposta em 06/09/2026
 60607  -- Lote 024..026: a perturbacao de GIBBS realizada no mesmo Hilbert da torre (estado fiel,
 60608  --   normalizado, distinto da orbita modular; resposta quadratica; calor/fonte por normalizacao);
 60609  --   o LIMITE TERMICO: para perfil constante nao tracial a preparacao NAO tem limite em norma
 60610  --   (nao-Cauchy) e o acoplamento da torre e ilimitado; corte com escala escolhida; AFINIDADE:
 60611  --   criterio exato (Cauchy <=> afinidade-limite > 0), estado global no Hilbert original, fiel e
 60612  --   ciclico; perfil gradual (muda em infinitos sitios, ainda fiel). Estatuto [REAL / INPUT / OPEN]:
 60613  --   selecao fisica, area, H3 dinamico, dimensao/assinatura, globalizacao e a classificacao geral
 60614  --   dos estados normais (disjuncao) seguem INPUT/OPEN — a bancada NAO promoveu nao-Cauchy a teorema
 60615  --   geral de disjuncao nem importou Kakutani.
 60616  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100%; manifestos 202/206/220;
 60617  --   3/3 auditores da bancada exit 0; recompilacao INDEPENDENTE 22/22, axiomas no trio; guarda de
 60618  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 60619  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 60620  -- ---------------------------------------------------------------------
 60621  import TGLExt.TowerThermalProfile
 60622  
 60623  set_option autoImplicit false
 60624  set_option maxHeartbeats 14000000
 60625  namespace ChatgptAudit.Thermal025
 60626  open Matrix Filter Topology Set TGLExt ChatgptAudit.Thermal024
 60627  noncomputable section
 60628  variable {ι κ : Type} [Fintype ι] [Fintype κ]
 60629  
 60630  def diagonalAffinity (p q : ι → ℝ) : ℝ := ∑ i, Real.sqrt (p i)*Real.sqrt (q i)
 60631  def gibbsAffinity (p : ι → ℝ) (s : ℝ) : ℝ := diagonalAffinity p (gibbsWeights p s)
 60632  
 60633  theorem diagonal_affinity_self (p : ι → ℝ) (hp : ∀ i, 0≤p i) (hs : ∑ i, p i=1) :
 60634      diagonalAffinity p p=1 := by
 60635    simp only [diagonalAffinity,Real.mul_self_sqrt (hp _),hs]
 60636  
 60637  theorem hellinger_sum_identity (p q : ι → ℝ) (hp : ∀ i, 0≤p i) (hq : ∀ i, 0≤q i)
 60638      (hs : ∑ i, p i=1) (ht : ∑ i, q i=1) :
 60639      (∑ i, (Real.sqrt (p i)-Real.sqrt (q i))^2)=2-2*diagonalAffinity p q := by
 60640    have he : ∀ i, (Real.sqrt (p i)-Real.sqrt (q i))^2=
 60641        p i+q i-2*(Real.sqrt (p i)*Real.sqrt (q i)) := by
 60642      intro i
 60643      nlinarith only [Real.sq_sqrt (hp i),Real.sq_sqrt (hq i)]
 60644    simp only [he,Finset.sum_sub_distrib,Finset.sum_add_distrib,←Finset.mul_sum,hs,ht,diagonalAffinity]
 60645    ring
 60646  
 60647  theorem diagonal_affinity_le_one (p q : ι → ℝ) (hp : ∀ i, 0≤p i) (hq : ∀ i, 0≤q i)
 60648      (hs : ∑ i, p i=1) (ht : ∑ i, q i=1) : diagonalAffinity p q≤1 := by
 60649    have hn : 0≤∑ i, (Real.sqrt (p i)-Real.sqrt (q i))^2 := Finset.sum_nonneg (fun i _ => sq_nonneg _)
 60650    rw [hellinger_sum_identity p q hp hq hs ht] at hn
 60651    linarith
 60652  
 60653  theorem diagonal_affinity_eq_one_iff (p q : ι → ℝ) (hp : ∀ i, 0≤p i) (hq : ∀ i, 0≤q i)
 60654      (hs : ∑ i, p i=1) (ht : ∑ i, q i=1) : diagonalAffinity p q=1 ↔ p=q := by
 60655    constructor
 60656    · intro he
 60657      have hz : (∑ i, (Real.sqrt (p i)-Real.sqrt (q i))^2)=0 := by
 60658        rw [hellinger_sum_identity p q hp hq hs ht,he]
 60659        ring
 60660      have hall := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => sq_nonneg (Real.sqrt (p i)-Real.sqrt (q i)))).mp hz
 60661      funext i
 60662      have hi := hall i (Finset.mem_univ i)
 60663      exact (Real.sqrt_inj (hp i) (hq i)).mp (sub_eq_zero.mp (sq_eq_zero_iff.mp hi))
 60664    · rintro rfl
 60665      exact diagonal_affinity_self p hp hs
 60666  
 60667  theorem diagonal_affinity_product (p r : ι → ℝ) (q z : κ → ℝ)
 60668      (hp : ∀ i, 0≤p i) (hr : ∀ i, 0≤r i) :
 60669      diagonalAffinity (productWeights p q) (productWeights r z)=diagonalAffinity p r*diagonalAffinity q z := by
 60670    simp only [diagonalAffinity,productWeights,Fintype.sum_prod_type,Real.sqrt_mul (hp _),Real.sqrt_mul (hr _)]
 60671    have he : ∀ i j, (Real.sqrt (p i)*Real.sqrt (q j))*(Real.sqrt (r i)*Real.sqrt (z j))=
 60672        (Real.sqrt (p i)*Real.sqrt (r i))*(Real.sqrt (q j)*Real.sqrt (z j)) := by
 60673      intro i j
 60674      ring
 60675    simp only [he,←Finset.mul_sum,←Finset.sum_mul]
 60676  
 60677  omit [Fintype ι] [Fintype κ] in
 60678  theorem weighted_sqrt_ratio (p r : ℝ) (hp : 0<p) (hr : 0≤r) :
 60679      p*Real.sqrt (r/p)=Real.sqrt p*Real.sqrt r := by
 60680    rw [Real.sqrt_div hr p,←mul_div_assoc]
 60681    apply (div_eq_iff (ne_of_gt (Real.sqrt_pos.mpr hp))).mpr
 60682    calc
 60683      p*Real.sqrt r=(Real.sqrt p*Real.sqrt p)*Real.sqrt r := by rw [Real.mul_self_sqrt (le_of_lt hp)]
 60684      _=(Real.sqrt p*Real.sqrt r)*Real.sqrt p := by ring
 60685  
 60686  variable [Nonempty ι]
 60687  
 60688  theorem diagonal_affinity_positive (p q : ι → ℝ) (hp : ∀ i, 0<p i) (hq : ∀ i, 0<q i) :
 60689      0<diagonalAffinity p q :=
 60690    Finset.sum_pos (fun i _ => mul_pos (Real.sqrt_pos.mpr (hp i)) (Real.sqrt_pos.mpr (hq i))) Finset.univ_nonempty
 60691  
 60692  theorem gibbs_fixed_iff_tracial (p : ι → ℝ) (hp : ∀ i, 0<p i) (hs : ∑ i, p i=1)
 60693      (s : ℝ) (hS : s≠0) : gibbsWeights p s=p ↔ ∀ i j, p i=p j := by
 60694    constructor
 60695    · intro hf i j
 60696      have hi := gibbs_log_weights p hp s i
 60697      have hj := gibbs_log_weights p hp s j
 60698      rw [hf] at hi hj
 60699      have hz : s*(modularScore p i-modularScore p j)=0 := by
 60700        unfold modularScore at *
 60701        nlinarith only [hi,hj]
 60702      have he := sub_eq_zero.mp ((mul_eq_zero.mp hz).resolve_left hS)
 60703      apply Real.log_injOn_pos (hp i) (hp j)
 60704      unfold modularScore at he
 60705      linarith only [he]
 60706    · intro ht
 60707      exact funext (gibbs_weights_tracial p hs ht s)
 60708  
 60709  theorem gibbs_affinity_positive (p : ι → ℝ) (hp : ∀ i, 0<p i) (s : ℝ) :
 60710      0<gibbsAffinity p s :=
 60711    diagonal_affinity_positive p _ hp (gibbs_weights_positive p hp s)
 60712  
 60713  theorem gibbs_affinity_lt_one (p : ι → ℝ) (hp : ∀ i, 0<p i) (hs : ∑ i, p i=1)
 60714      (s : ℝ) (hS : s≠0) (hn : ∃ i j, p i≠p j) : gibbsAffinity p s<1 := by
 60715    have hle := diagonal_affinity_le_one p (gibbsWeights p s) (fun i => (hp i).le)
 60716      (fun i => (gibbs_weights_positive p hp s i).le) hs (gibbs_weights_normalized p hp s)
 60717    apply lt_of_le_of_ne hle
 60718    intro he
 60719    have hf := (diagonal_affinity_eq_one_iff p (gibbsWeights p s) (fun i => (hp i).le)
 60720      (fun i => (gibbs_weights_positive p hp s i).le) hs (gibbs_weights_normalized p hp s)).mp he
 60721    obtain ⟨i,j,hij⟩ := hn
 60722    exact hij ((gibbs_fixed_iff_tracial p hp hs s hS).mp hf.symm i j)
 60723  
 60724  theorem gibbs_filter_affinity (p : ι → ℝ) (hp : ∀ i, 0<p i) (s : ℝ) :
 60725      (∑ i, p i*Real.sqrt (gibbsWeights p s i/p i))=gibbsAffinity p s := by
 60726    apply Finset.sum_congr rfl
 60727    intro i _
 60728    exact weighted_sqrt_ratio (p i) _ (hp i) (gibbs_weights_positive p hp s i).le
 60729  
 60730  theorem gibbs_affinity_product (p : ι → ℝ) (q : κ → ℝ)
 60731      (hp : ∀ i, 0<p i) (hq : ∀ j, 0<q j) (s : ℝ) :
 60732      gibbsAffinity (productWeights p q) s=gibbsAffinity p s*gibbsAffinity q s := by
 60733    unfold gibbsAffinity
 60734    rw [gibbs_weights_product p q hp hq]
 60735    exact diagonal_affinity_product p _ q _ (fun i => (hp i).le)
 60736      (fun i => (gibbs_weights_positive p hp s i).le)
 60737  
 60738  theorem gibbs_amplitude_product (p : ι → ℝ) (q : κ → ℝ)
 60739      (hp : ∀ i, 0<p i) (hq : ∀ j, 0<q j) (s : ℝ) (i : ι) (j : κ) :
 60740      Real.sqrt (gibbsWeights (productWeights p q) s (i,j)/productWeights p q (i,j))=
 60741        Real.sqrt (gibbsWeights p s i/p i)*Real.sqrt (gibbsWeights q s j/q j) := by
 60742    rw [gibbs_weights_product p q hp hq]
 60743    have he : productWeights (gibbsWeights p s) (gibbsWeights q s) (i,j)/productWeights p q (i,j)=
 60744        (gibbsWeights p s i/p i)*(gibbsWeights q s j/q j) := by
 60745      unfold productWeights
 60746      field_simp [ne_of_gt (hp i),ne_of_gt (hq j)]
 60747    rw [he,Real.sqrt_mul (le_of_lt (div_pos (gibbs_weights_positive p hp s i) (hp i)))]
 60748  
 60749  #print axioms diagonal_affinity_self
 60750  #print axioms hellinger_sum_identity
 60751  #print axioms diagonal_affinity_le_one
 60752  #print axioms diagonal_affinity_eq_one_iff
 60753  #print axioms diagonal_affinity_product
 60754  #print axioms weighted_sqrt_ratio
 60755  #print axioms diagonal_affinity_positive
 60756  #print axioms gibbs_fixed_iff_tracial
 60757  #print axioms gibbs_affinity_positive
 60758  #print axioms gibbs_affinity_lt_one
 60759  #print axioms gibbs_filter_affinity
 60760  #print axioms gibbs_affinity_product
 60761  #print axioms gibbs_amplitude_product
 60762  end
 60763  end ChatgptAudit.Thermal025
 60764  ''',
 60765      "TGLExt/GibbsProductLaw.lean":
 60766  r'''-- ---------------------------------------------------------------------
 60767  -- PEDRA DA BANCADA CHATGPT — ENTREGA_025 (06/09/2026), transposta em 06/09/2026
 60768  -- Lote 024..026: a perturbacao de GIBBS realizada no mesmo Hilbert da torre (estado fiel,
 60769  --   normalizado, distinto da orbita modular; resposta quadratica; calor/fonte por normalizacao);
 60770  --   o LIMITE TERMICO: para perfil constante nao tracial a preparacao NAO tem limite em norma
 60771  --   (nao-Cauchy) e o acoplamento da torre e ilimitado; corte com escala escolhida; AFINIDADE:
 60772  --   criterio exato (Cauchy <=> afinidade-limite > 0), estado global no Hilbert original, fiel e
 60773  --   ciclico; perfil gradual (muda em infinitos sitios, ainda fiel). Estatuto [REAL / INPUT / OPEN]:
 60774  --   selecao fisica, area, H3 dinamico, dimensao/assinatura, globalizacao e a classificacao geral
 60775  --   dos estados normais (disjuncao) seguem INPUT/OPEN — a bancada NAO promoveu nao-Cauchy a teorema
 60776  --   geral de disjuncao nem importou Kakutani.
 60777  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100%; manifestos 202/206/220;
 60778  --   3/3 auditores da bancada exit 0; recompilacao INDEPENDENTE 22/22, axiomas no trio; guarda de
 60779  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 60780  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 60781  -- ---------------------------------------------------------------------
 60782  import TGLExt.GibbsGravityControls
 60783  
 60784  set_option autoImplicit false
 60785  set_option maxHeartbeats 10000000
 60786  namespace ChatgptAudit.Thermal025
 60787  open Matrix Filter Topology Set TGLExt ChatgptAudit.Thermal024
 60788  noncomputable section
 60789  variable {ι κ : Type} [Fintype ι] [Fintype κ]
 60790  
 60791  omit [Fintype ι] [Fintype κ] in
 60792  theorem modular_score_product (p : ι → ℝ) (q : κ → ℝ)
 60793      (hp : ∀ i, 0<p i) (hq : ∀ j, 0<q j) (i : ι) (j : κ) :
 60794      modularScore (productWeights p q) (i,j)=modularScore p i+modularScore q j := by
 60795    unfold modularScore productWeights
 60796    rw [Real.log_mul (ne_of_gt (hp i)) (ne_of_gt (hq j))]
 60797    ring
 60798  
 60799  omit [Fintype ι] [Fintype κ] in
 60800  theorem gibbs_atom_product (p : ι → ℝ) (q : κ → ℝ)
 60801      (hp : ∀ i, 0<p i) (hq : ∀ j, 0<q j) (s : ℝ) (i : ι) (j : κ) :
 60802      gibbsAtom (productWeights p q) s (i,j)=gibbsAtom p s i*gibbsAtom q s j := by
 60803    unfold gibbsAtom
 60804    rw [modular_score_product p q hp hq]
 60805    have he : -s*(modularScore p i+modularScore q j)= -s*modularScore p i+-s*modularScore q j := by ring
 60806    rw [he,Real.exp_add]
 60807    unfold productWeights
 60808    ring
 60809  
 60810  theorem gibbs_partition_product (p : ι → ℝ) (q : κ → ℝ)
 60811      (hp : ∀ i, 0<p i) (hq : ∀ j, 0<q j) (s : ℝ) :
 60812      gibbsPartition (productWeights p q) s=gibbsPartition p s*gibbsPartition q s := by
 60813    simp only [gibbsPartition,Fintype.sum_prod_type,gibbs_atom_product p q hp hq,
 60814      ←Finset.mul_sum,←Finset.sum_mul]
 60815  
 60816  theorem gibbs_weights_product (p : ι → ℝ) (q : κ → ℝ)
 60817      (hp : ∀ i, 0<p i) (hq : ∀ j, 0<q j) (s : ℝ) :
 60818      gibbsWeights (productWeights p q) s=productWeights (gibbsWeights p s) (gibbsWeights q s) := by
 60819    funext x
 60820    rcases x with ⟨i,j⟩
 60821    change gibbsAtom (productWeights p q) s (i,j)/gibbsPartition (productWeights p q) s=
 60822      (gibbsAtom p s i/gibbsPartition p s)*(gibbsAtom q s j/gibbsPartition q s)
 60823    rw [gibbs_atom_product p q hp hq,gibbs_partition_product p q hp hq]
 60824    simp only [div_eq_mul_inv,_root_.mul_inv_rev]
 60825    ring
 60826  
 60827  theorem product_expectation_add (p : ι → ℝ) (q : κ → ℝ) (f : ι → ℝ) (g : κ → ℝ)
 60828      (hp : ∑ i, p i=1) (hq : ∑ j, q j=1) :
 60829      (∑ x, productWeights p q x*(f x.1+g x.2))=(∑ i, p i*f i)+(∑ j, q j*g j) := by
 60830    simp only [productWeights,Fintype.sum_prod_type]
 60831    have he : ∀ i j, p i*q j*(f i+g j)=(p i*f i)*q j+p i*(q j*g j) := by
 60832      intro i j
 60833      ring
 60834    simp only [he,Finset.sum_add_distrib,←Finset.mul_sum,←Finset.sum_mul,hp,hq,mul_one,one_mul]
 60835  
 60836  variable [Nonempty ι] [Nonempty κ]
 60837  
 60838  theorem gibbs_product_entropy (p : ι → ℝ) (q : κ → ℝ)
 60839      (hp : ∀ i, 0<p i) (hq : ∀ j, 0<q j) (s : ℝ) :
 60840      finiteEntropy (gibbsWeights (productWeights p q) s)=
 60841        finiteEntropy (gibbsWeights p s)+finiteEntropy (gibbsWeights q s) := by
 60842    rw [gibbs_weights_product p q hp hq]
 60843    exact finiteEntropy_product _ _ (gibbs_weights_normalized p hp s) (gibbs_weights_normalized q hq s)
 60844  
 60845  theorem gibbs_mean_product (p : ι → ℝ) (q : κ → ℝ)
 60846      (hp : ∀ i, 0<p i) (hq : ∀ j, 0<q j) (s : ℝ) :
 60847      gibbsMean (productWeights p q) s=gibbsMean p s+gibbsMean q s := by
 60848    unfold gibbsMean
 60849    rw [gibbs_weights_product p q hp hq]
 60850    have he : (fun x : ι×κ => modularScore (productWeights p q) x)=
 60851        (fun x => modularScore p x.1+modularScore q x.2) := by
 60852      funext x
 60853      exact modular_score_product p q hp hq x.1 x.2
 60854    simp_rw [show ∀ x : ι×κ, modularScore (productWeights p q) x=
 60855      modularScore p x.1+modularScore q x.2 from congrFun he]
 60856    exact product_expectation_add _ _ _ _ (gibbs_weights_normalized p hp s) (gibbs_weights_normalized q hq s)
 60857  
 60858  #print axioms modular_score_product
 60859  #print axioms gibbs_atom_product
 60860  #print axioms gibbs_partition_product
 60861  #print axioms gibbs_weights_product
 60862  #print axioms product_expectation_add
 60863  #print axioms gibbs_product_entropy
 60864  #print axioms gibbs_mean_product
 60865  end
 60866  end ChatgptAudit.Thermal025
 60867  ''',
 60868      "TGLExt/GibbsProductVariance.lean":
 60869  r'''-- ---------------------------------------------------------------------
 60870  -- PEDRA DA BANCADA CHATGPT — ENTREGA_025 (06/09/2026), transposta em 06/09/2026
 60871  -- Lote 024..026: a perturbacao de GIBBS realizada no mesmo Hilbert da torre (estado fiel,
 60872  --   normalizado, distinto da orbita modular; resposta quadratica; calor/fonte por normalizacao);
 60873  --   o LIMITE TERMICO: para perfil constante nao tracial a preparacao NAO tem limite em norma
 60874  --   (nao-Cauchy) e o acoplamento da torre e ilimitado; corte com escala escolhida; AFINIDADE:
 60875  --   criterio exato (Cauchy <=> afinidade-limite > 0), estado global no Hilbert original, fiel e
 60876  --   ciclico; perfil gradual (muda em infinitos sitios, ainda fiel). Estatuto [REAL / INPUT / OPEN]:
 60877  --   selecao fisica, area, H3 dinamico, dimensao/assinatura, globalizacao e a classificacao geral
 60878  --   dos estados normais (disjuncao) seguem INPUT/OPEN — a bancada NAO promoveu nao-Cauchy a teorema
 60879  --   geral de disjuncao nem importou Kakutani.
 60880  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100%; manifestos 202/206/220;
 60881  --   3/3 auditores da bancada exit 0; recompilacao INDEPENDENTE 22/22, axiomas no trio; guarda de
 60882  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 60883  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 60884  -- ---------------------------------------------------------------------
 60885  import TGLExt.GibbsProductLaw
 60886  
 60887  set_option autoImplicit false
 60888  set_option maxHeartbeats 12000000
 60889  namespace ChatgptAudit.Thermal025
 60890  open Matrix Filter Topology Set TGLExt ChatgptAudit.Thermal024
 60891  noncomputable section
 60892  variable {ι κ : Type} [Fintype ι] [Fintype κ]
 60893  
 60894  theorem modular_mean_product (p : ι → ℝ) (q : κ → ℝ)
 60895      (hp : ∀ i, 0<p i) (hq : ∀ j, 0<q j) (hs : ∑ i, p i=1) (ht : ∑ j, q j=1) :
 60896      modularMean (productWeights p q)=modularMean p+modularMean q := by
 60897    have he : modularScore (productWeights p q)=(fun x => modularScore p x.1+modularScore q x.2) := by
 60898      funext x
 60899      exact modular_score_product p q hp hq x.1 x.2
 60900    unfold modularMean
 60901    rw [he]
 60902    exact product_expectation_add p q _ _ hs ht
 60903  
 60904  theorem product_second_moment (p : ι → ℝ) (q : κ → ℝ) (f : ι → ℝ) (g : κ → ℝ)
 60905      (hp : ∑ i, p i=1) (hq : ∑ j, q j=1) :
 60906      (∑ x, productWeights p q x*(f x.1+g x.2)^2)=
 60907        (∑ i, p i*(f i)^2)+(∑ j, q j*(g j)^2)+2*(∑ i, p i*f i)*(∑ j, q j*g j) := by
 60908    simp only [productWeights,Fintype.sum_prod_type]
 60909    have he : ∀ i j, p i*q j*(f i+g j)^2=
 60910        (p i*(f i)^2)*q j+p i*(q j*(g j)^2)+2*(p i*f i)*(q j*g j) := by
 60911      intro i j
 60912      ring
 60913    simp only [he,Finset.sum_add_distrib,←Finset.mul_sum,←Finset.sum_mul,hp,hq,mul_one,one_mul]
 60914  
 60915  theorem modular_variance_product (p : ι → ℝ) (q : κ → ℝ)
 60916      (hp : ∀ i, 0<p i) (hq : ∀ j, 0<q j) (hs : ∑ i, p i=1) (ht : ∑ j, q j=1) :
 60917      modularVariance (productWeights p q)=modularVariance p+modularVariance q := by
 60918    rw [modular_variance_second_moment _ (product_weights_sum p q hs ht),
 60919      modular_mean_product p q hp hq hs ht,
 60920      modular_variance_second_moment p hs,modular_variance_second_moment q ht]
 60921    have he : modularScore (productWeights p q)=(fun x => modularScore p x.1+modularScore q x.2) := by
 60922      funext x
 60923      exact modular_score_product p q hp hq x.1 x.2
 60924    rw [he,product_second_moment p q _ _ hs ht]
 60925    unfold modularMean
 60926    ring
 60927  
 60928  theorem tower_variance_zero (P : SiteProfile) :
 60929      modularVariance (towerW P 0)=modularVariance (siteW (P.w 0)) := rfl
 60930  
 60931  theorem tower_variance_succ (P : SiteProfile) (N : ℕ) :
 60932      modularVariance (towerW P (N+1))=
 60933        modularVariance (towerW P N)+modularVariance (siteW (P.w (N+1))) := by
 60934    change modularVariance (productWeights (towerW P N) (siteW (P.w (N+1))))=_
 60935    exact modular_variance_product _ _ (towerW_pos P N) (siteW_pos (P.pos _) (P.lt_one _))
 60936      (towerW_sum P N) (siteW_sum _)
 60937  
 60938  theorem tower_variance_sum (P : SiteProfile) (N : ℕ) :
 60939      modularVariance (towerW P N)=∑ n∈Finset.range (N+1), modularVariance (siteW (P.w n)) := by
 60940    induction N with
 60941    | zero =>
 60942      rw [Finset.sum_range_succ,Finset.sum_range_zero,zero_add]
 60943      exact tower_variance_zero P
 60944    | succ N ih => rw [tower_variance_succ,Finset.sum_range_succ,ih]
 60945  
 60946  theorem tower_variance_uniform (P : SiteProfile) (q : ℝ) (hP : ∀ n, P.w n=q) (N : ℕ) :
 60947      modularVariance (towerW P N)=((N:ℝ)+1)*modularVariance (siteW q) := by
 60948    rw [tower_variance_sum]
 60949    simp only [hP,Finset.sum_const,Finset.card_range,nsmul_eq_mul,Nat.cast_add,Nat.cast_one]
 60950  
 60951  #print axioms modular_mean_product
 60952  #print axioms product_second_moment
 60953  #print axioms modular_variance_product
 60954  #print axioms tower_variance_zero
 60955  #print axioms tower_variance_succ
 60956  #print axioms tower_variance_sum
 60957  #print axioms tower_variance_uniform
 60958  end
 60959  end ChatgptAudit.Thermal025
 60960  ''',
 60961      "TGLExt/ThermalCutoffResponse.lean":
 60962  r'''-- ---------------------------------------------------------------------
 60963  -- PEDRA DA BANCADA CHATGPT — ENTREGA_025 (06/09/2026), transposta em 06/09/2026
 60964  -- Lote 024..026: a perturbacao de GIBBS realizada no mesmo Hilbert da torre (estado fiel,
 60965  --   normalizado, distinto da orbita modular; resposta quadratica; calor/fonte por normalizacao);
 60966  --   o LIMITE TERMICO: para perfil constante nao tracial a preparacao NAO tem limite em norma
 60967  --   (nao-Cauchy) e o acoplamento da torre e ilimitado; corte com escala escolhida; AFINIDADE:
 60968  --   criterio exato (Cauchy <=> afinidade-limite > 0), estado global no Hilbert original, fiel e
 60969  --   ciclico; perfil gradual (muda em infinitos sitios, ainda fiel). Estatuto [REAL / INPUT / OPEN]:
 60970  --   selecao fisica, area, H3 dinamico, dimensao/assinatura, globalizacao e a classificacao geral
 60971  --   dos estados normais (disjuncao) seguem INPUT/OPEN — a bancada NAO promoveu nao-Cauchy a teorema
 60972  --   geral de disjuncao nem importou Kakutani.
 60973  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100%; manifestos 202/206/220;
 60974  --   3/3 auditores da bancada exit 0; recompilacao INDEPENDENTE 22/22, axiomas no trio; guarda de
 60975  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 60976  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 60977  -- ---------------------------------------------------------------------
 60978  import TGLExt.TowerThermalOverlap
 60979  
 60980  set_option autoImplicit false
 60981  set_option maxHeartbeats 14000000
 60982  namespace ChatgptAudit.Thermal025
 60983  open Matrix Filter Topology Set TGLExt ChatgptAudit.Thermal024 ChatgptAudit.Micro021
 60984  noncomputable section
 60985  
 60986  def cutoffSize (N : ℕ) : ℝ := (N:ℝ)+1
 60987  def cutoffFrequency (frequency : ℝ) (N : ℕ) : ℝ := frequency/Real.sqrt (cutoffSize N)
 60988  def cutoffParameter (frequency t : ℝ) (N : ℕ) : ℝ := (frequency*t)^2/cutoffSize N
 60989  
 60990  theorem cutoff_size_positive (N : ℕ) : 0<cutoffSize N := by unfold cutoffSize; positivity
 60991  
 60992  theorem cutoff_frequency_square (frequency : ℝ) (N : ℕ) :
 60993      (cutoffFrequency frequency N)^2=frequency^2/cutoffSize N := by
 60994    rw [cutoffFrequency,div_pow,Real.sq_sqrt (cutoff_size_positive N).le]
 60995  
 60996  theorem cutoff_parameter_matches (frequency t : ℝ) (N : ℕ) :
 60997      (cutoffFrequency frequency N*t)^2=cutoffParameter frequency t N := by
 60998    rw [mul_pow,cutoff_frequency_square]
 60999    unfold cutoffParameter
 61000    ring
 61001  
 61002  theorem cutoff_size_tends_infinity : Tendsto cutoffSize atTop atTop := by
 61003    change Tendsto (fun N : ℕ => (N:ℝ)+1) atTop atTop
 61004    have ht : Tendsto (fun N : ℕ => ((N+1:ℕ):ℝ)) atTop atTop :=
 61005      tendsto_natCast_atTop_atTop.comp (tendsto_add_atTop_nat 1)
 61006    simpa only [Nat.cast_add,Nat.cast_one] using ht
 61007  
 61008  theorem cutoff_parameter_tends_zero (frequency t : ℝ) :
 61009      Tendsto (cutoffParameter frequency t) atTop (𝓝 0) := by
 61010    change Tendsto (fun N : ℕ => (frequency*t)^2/((N:ℝ)+1)) atTop (𝓝 0)
 61011    have ht := (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).const_mul ((frequency*t)^2)
 61012    simpa only [mul_one_div,mul_zero] using ht
 61013  
 61014  theorem tower_coupling_uniform (P : SiteProfile) (q : ℝ) (hP : ∀ n, P.w n=q) (N : ℕ) :
 61015      gibbsCoupling (towerW P N)=cutoffSize N*gibbsCoupling (siteW q) := by
 61016    unfold gibbsCoupling cutoffSize
 61017    rw [tower_variance_uniform P q hP]
 61018    ring
 61019  
 61020  theorem stationary_site_variance_positive (P : SiteProfile) (q : ℝ) (hP : ∀ n, P.w n=q) (hq : q≠1/2) :
 61021      0 < modularVariance (siteW q) := by
 61022    have h0 : 0<q := by rw [←hP 0]; exact P.pos 0
 61023    have h1 : q<1 := by rw [←hP 0]; exact P.lt_one 0
 61024    exact binary_gibbs_variance_positive q h0 h1 hq
 61025  
 61026  theorem tower_coupling_unbounded (P : SiteProfile) (q : ℝ) (hP : ∀ n, P.w n=q) (hq : q≠1/2) :
 61027      Tendsto (fun N : ℕ => gibbsCoupling (towerW P N)) atTop atTop := by
 61028    have hc : 0<gibbsCoupling (siteW q) := div_pos (stationary_site_variance_positive P q hP hq) Real.pi_pos
 61029    have ht := Tendsto.const_mul_atTop hc cutoff_size_tends_infinity
 61030    simpa only [tower_coupling_uniform P q hP,mul_comm] using ht
 61031  
 61032  theorem cutoff_response_equals_site (P : SiteProfile) (q : ℝ) (hP : ∀ n, P.w n=q) (frequency : ℝ) (N : ℕ) :
 61033      gibbsResponse (towerW P N) (cutoffFrequency frequency N)=gibbsResponse (siteW q) frequency := by
 61034    unfold gibbsResponse
 61035    rw [cutoff_frequency_square,tower_variance_uniform P q hP]
 61036    change -(frequency^2/cutoffSize N)*(cutoffSize N*modularVariance (siteW q))=_
 61037    field_simp [ne_of_gt (cutoff_size_positive N)]
 61038  
 61039  theorem cutoff_modular_limit (P : SiteProfile) (q : ℝ) (hP : ∀ n, P.w n=q) (frequency : ℝ) (N : ℕ) :
 61040      Tendsto (fun t => modularIncrement (towerW P N)
 61041        (gibbsWeights (towerW P N) (cutoffParameter frequency t N))/t^2) (𝓝[<] 0)
 61042        (𝓝 (-frequency^2*modularVariance (siteW q))) := by
 61043    have ht := quadratic_gibbs_modular_limit (towerW P N) (towerW_pos P N) (towerW_sum P N) (cutoffFrequency frequency N)
 61044    change Tendsto _ _ (𝓝 (gibbsResponse (towerW P N) (cutoffFrequency frequency N))) at ht
 61045    rw [cutoff_response_equals_site P q hP] at ht
 61046    simpa only [quadraticGibbsWeights,cutoff_parameter_matches,gibbsResponse] using ht
 61047  
 61048  theorem cutoff_entropy_limit (P : SiteProfile) (q : ℝ) (hP : ∀ n, P.w n=q) (frequency : ℝ) (N : ℕ) :
 61049      Tendsto (fun t => (finiteEntropy (gibbsWeights (towerW P N) (cutoffParameter frequency t N))-
 61050        finiteEntropy (towerW P N))/t^2) (𝓝[<] 0) (𝓝 (-frequency^2*modularVariance (siteW q))) := by
 61051    have ht := quadratic_gibbs_entropy_limit (towerW P N) (towerW_pos P N) (towerW_sum P N) (cutoffFrequency frequency N)
 61052    change Tendsto _ _ (𝓝 (gibbsResponse (towerW P N) (cutoffFrequency frequency N))) at ht
 61053    rw [cutoff_response_equals_site P q hP] at ht
 61054    simpa only [quadraticGibbsWeights,cutoff_parameter_matches,gibbsResponse] using ht
 61055  
 61056  theorem cutoff_relative_entropy_limit (P : SiteProfile) (frequency : ℝ) (N : ℕ) :
 61057      Tendsto (fun t => diagonalRelativeEntropy
 61058        (gibbsWeights (towerW P N) (cutoffParameter frequency t N)) (towerW P N)/t^2) (𝓝[<] 0) (𝓝 0) := by
 61059    simpa only [quadraticGibbsWeights,cutoff_parameter_matches] using
 61060      quadratic_gibbs_relative_entropy_zero (towerW P N) (towerW_pos P N) (towerW_sum P N) (cutoffFrequency frequency N)
 61061  
 61062  theorem cutoff_state_entropy_limit (P : SiteProfile) (q : ℝ) (hP : ∀ n, P.w n=q) (frequency : ℝ) (N : ℕ) :
 61063      Tendsto (fun t => (finiteEntropy (towerGibbsReadWeights P N (cutoffParameter frequency t N))-
 61064        finiteEntropy (towerW P N))/t^2) (𝓝[<] 0) (𝓝 (-frequency^2*modularVariance (siteW q))) := by
 61065    simpa only [tower_gibbs_read_weights] using cutoff_entropy_limit P q hP frequency N
 61066  
 61067  theorem thermal_local_state_continuous (P : SiteProfile) (L : ℕ) (a : Matrix (chainIdx L) (chainIdx L) ℂ) :
 61068      Continuous (fun s => towerGibbsState P L s (towerPi P a)) := by
 61069    have he : (fun s => towerGibbsState P L s (towerPi P a))=
 61070        (fun s => ∑ i, (gibbsWeights (towerW P L) s i:ℂ)*a i i) := by
 61071      funext s
 61072      exact tower_gibbs_local_state P L s a
 61073    rw [he]
 61074    apply continuous_finsetSum
 61075    intro i _
 61076    exact (Complex.continuous_ofReal.comp (gibbs_weights_continuous _ (towerW_pos P L) i)).mul continuous_const
 61077  
 61078  theorem cutoff_local_state_returns_reference (P : SiteProfile) (L : ℕ)
 61079      (a : Matrix (chainIdx L) (chainIdx L) ℂ) (frequency t : ℝ) :
 61080      Tendsto (fun N : ℕ => towerGibbsState P N (cutoffParameter frequency t N) (towerPi P a))
 61081        atTop (𝓝 (omegaState P (towerPi P a))) := by
 61082    have ht := ((thermal_local_state_continuous P L a).continuousAt (x := 0)).tendsto.comp
 61083      (cutoff_parameter_tends_zero frequency t)
 61084    rw [tower_gibbs_state_zero] at ht
 61085    have he : (fun N : ℕ => towerGibbsState P N (cutoffParameter frequency t N) (towerPi P a))=ᶠ[atTop]
 61086        (fun N : ℕ => towerGibbsState P L (cutoffParameter frequency t N) (towerPi P a)) := by
 61087      filter_upwards [eventually_ge_atTop L] with N hN
 61088      exact thermal_tower_marginal P _ hN a
 61089    exact ht.congr' he.symm
 61090  
 61091  #print axioms cutoff_size_positive
 61092  #print axioms cutoff_frequency_square
 61093  #print axioms cutoff_parameter_matches
 61094  #print axioms cutoff_size_tends_infinity
 61095  #print axioms cutoff_parameter_tends_zero
 61096  #print axioms tower_coupling_uniform
 61097  #print axioms stationary_site_variance_positive
 61098  #print axioms tower_coupling_unbounded
 61099  #print axioms cutoff_response_equals_site
 61100  #print axioms cutoff_modular_limit
 61101  #print axioms cutoff_entropy_limit
 61102  #print axioms cutoff_relative_entropy_limit
 61103  #print axioms cutoff_state_entropy_limit
 61104  #print axioms thermal_local_state_continuous
 61105  #print axioms cutoff_local_state_returns_reference
 61106  end
 61107  end ChatgptAudit.Thermal025
 61108  ''',
 61109      "TGLExt/ThermalLimitControls.lean":
 61110  r'''-- ---------------------------------------------------------------------
 61111  -- PEDRA DA BANCADA CHATGPT — ENTREGA_025 (06/09/2026), transposta em 06/09/2026
 61112  -- Lote 024..026: a perturbacao de GIBBS realizada no mesmo Hilbert da torre (estado fiel,
 61113  --   normalizado, distinto da orbita modular; resposta quadratica; calor/fonte por normalizacao);
 61114  --   o LIMITE TERMICO: para perfil constante nao tracial a preparacao NAO tem limite em norma
 61115  --   (nao-Cauchy) e o acoplamento da torre e ilimitado; corte com escala escolhida; AFINIDADE:
 61116  --   criterio exato (Cauchy <=> afinidade-limite > 0), estado global no Hilbert original, fiel e
 61117  --   ciclico; perfil gradual (muda em infinitos sitios, ainda fiel). Estatuto [REAL / INPUT / OPEN]:
 61118  --   selecao fisica, area, H3 dinamico, dimensao/assinatura, globalizacao e a classificacao geral
 61119  --   dos estados normais (disjuncao) seguem INPUT/OPEN — a bancada NAO promoveu nao-Cauchy a teorema
 61120  --   geral de disjuncao nem importou Kakutani.
 61121  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100%; manifestos 202/206/220;
 61122  --   3/3 auditores da bancada exit 0; recompilacao INDEPENDENTE 22/22, axiomas no trio; guarda de
 61123  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 61124  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 61125  -- ---------------------------------------------------------------------
 61126  import TGLExt.ThermalCutoffResponse
 61127  
 61128  set_option autoImplicit false
 61129  set_option maxHeartbeats 14000000
 61130  namespace ChatgptAudit.Thermal025
 61131  open Matrix Filter Topology Set TGLExt ChatgptAudit.Thermal024 ChatgptAudit.Micro021
 61132    ChatgptAudit.Coherent023 ChatgptAudit.Flow019 ChatgptAudit.Flow020 ChatgptAudit.Screen014
 61133  open scoped ContDiff Matrix.Norms.Elementwise
 61134  noncomputable section
 61135  
 61136  def halfThermalReference : SiteProfile where
 61137    w _ := 1/2
 61138    pos _ := by norm_num
 61139    lt_one _ := by norm_num
 61140  
 61141  def thirdThermalReference : SiteProfile where
 61142    w _ := 1/3
 61143    pos _ := by norm_num
 61144    lt_one _ := by norm_num
 61145  
 61146  theorem half_site_equal : ∀ i j : Fin 2, siteW (1/2) i=siteW (1/2) j := by
 61147    intro i j
 61148    fin_cases i <;> fin_cases j <;> norm_num [siteW]
 61149  
 61150  theorem half_gibbs_affinity (s : ℝ) : gibbsAffinity (siteW (1/2)) s=1 := by
 61151    have hf : gibbsWeights (siteW (1/2)) s=siteW (1/2) :=
 61152      funext (gibbs_weights_tracial _ (siteW_sum _) half_site_equal s)
 61153    unfold gibbsAffinity
 61154    rw [hf]
 61155    exact diagonal_affinity_self _ (fun i => (siteW_pos (by norm_num) (by norm_num) i).le) (siteW_sum _)
 61156  
 61157  theorem half_thermal_vectors_fixed (N : ℕ) (s : ℝ) :
 61158      towerGibbsVector halfThermalReference N s=hOmega halfThermalReference := by
 61159    have hi := tower_gibbs_uniform_overlap halfThermalReference (1/2) (fun _ => rfl) s N
 61160    rw [half_gibbs_affinity,one_pow,Complex.ofReal_one] at hi
 61161    have hz : ‖hOmega halfThermalReference-towerGibbsVector halfThermalReference N s‖^2=0 := by
 61162      rw [norm_sub_sq (𝕜 := ℂ),hOmega_norm,tower_gibbs_vector_norm,hi]
 61163      norm_num
 61164    exact (sub_eq_zero.mp (norm_eq_zero.mp (sq_eq_zero_iff.mp hz))).symm
 61165  
 61166  theorem half_thermal_variance_zero (N : ℕ) : modularVariance (towerW halfThermalReference N)=0 := by
 61167    have hv : modularVariance (siteW (1/2))=0 :=
 61168      (modular_variance_zero_iff_tracial _ (siteW_pos (by norm_num) (by norm_num)) (siteW_sum _)).mpr half_site_equal
 61169    rw [tower_variance_uniform halfThermalReference (1/2) (fun _ => rfl),hv,mul_zero]
 61170  
 61171  theorem third_thermal_vectors_not_cauchy (s : ℝ) (hs : s≠0) :
 61172      ¬CauchySeq (fun N : ℕ => towerGibbsVector thirdThermalReference N s) :=
 61173    thermal_vectors_not_cauchy thirdThermalReference (1/3) (fun _ => rfl) s hs (by norm_num)
 61174  
 61175  theorem third_thermal_coupling_unbounded :
 61176      Tendsto (fun N : ℕ => gibbsCoupling (towerW thirdThermalReference N)) atTop atTop :=
 61177    tower_coupling_unbounded thirdThermalReference (1/3) (fun _ => rfl) (by norm_num)
 61178  
 61179  theorem cutoff_heat_matching
 61180      {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4} {x d : Coordinate4}
 61181      (S : EquilibriumScreenData U g Gamma x d) (gInv : TensorField4) (w : CovectorField4)
 61182      (P : SiteProfile) (q : ℝ) (hP : ∀ n, P.w n=q) (N : ℕ) (rate : ℝ)
 61183      (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 61184      (hT : ∀ i j, DifferentiableOn ℝ (fun y => covectorStressField g gInv w (gibbsCoupling (siteW q)) y i j) U)
 61185      (hn : tensorQuad (g x) d=0) :
 61186      Tendsto (fun t => microscopicHeatError
 61187        (quadraticGibbsCurve (towerW P N) (towerW_pos P N) (towerW_sum P N)
 61188          (cutoffFrequency (covectorRead (w x) d) N)) rate
 61189        (constructedHeat S (covectorStressField g gInv w (gibbsCoupling (siteW q))) rate hU hg hT) t/t^2)
 61190        (𝓝[<] 0) (𝓝 0) := by
 61191    let T := covectorStressField g gInv w (gibbsCoupling (siteW q))
 61192    have he : gibbsResponse (towerW P N) (cutoffFrequency (covectorRead (w x) d) N)=
 61193        -Real.pi*tensorQuad (T x) d :=
 61194      (cutoff_response_equals_site P q hP _ N).trans
 61195        (gibbs_response_null_stress (siteW q) (g x) (gInv x) (w x) d hn)
 61196    have hl := gibbs_heat_error_limit (towerW P N) (towerW_pos P N) (towerW_sum P N)
 61197      (cutoffFrequency (covectorRead (w x) d) N) rate (constructedHeat S T rate hU hg hT)
 61198      (-rate*tensorQuad (T x) d/2) (constructed_heat_quadratic_limit S T rate hU hg hT)
 61199    rw [he] at hl
 61200    have hz : -rate*tensorQuad (T x) d/2-rate/(2*Real.pi)*(-Real.pi*tensorQuad (T x) d)=0 := by
 61201      field_simp [Real.pi_ne_zero]
 61202      ring
 61203    rwa [hz] at hl
 61204  
 61205  theorem cutoff_area_matching_iff_ricci
 61206      {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4} {x d : Coordinate4}
 61207      (S : EquilibriumScreenData U g Gamma x d) (gInv : TensorField4) (w : CovectorField4)
 61208      (P : SiteProfile) (q : ℝ) (hP : ∀ n, P.w n=q) (N : ℕ) (eta : ℝ)
 61209      (hU : IsOpen U) (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma)
 61210      (ht : ∀ i j k, Gamma x i k j=Gamma x j k i) (hn : tensorQuad (g x) d=0) :
 61211      Tendsto (fun t => microscopicAreaError
 61212        (quadraticGibbsCurve (towerW P N) (towerW_pos P N) (towerW_sum P N)
 61213          (cutoffFrequency (covectorRead (w x) d) N)) eta
 61214        (inducedArea g S.curve S.screen.vectors) t/t^2) (𝓝[<] 0) (𝓝 0) ↔
 61215        eta*tensorQuad (coordinateRicci Gamma x) d=
 61216          2*Real.pi*tensorQuad (covectorStressField g gInv w (gibbsCoupling (siteW q)) x) d := by
 61217    have hl := gibbs_area_error_limit S (towerW P N) (towerW_pos P N) (towerW_sum P N)
 61218      (cutoffFrequency (covectorRead (w x) d) N) eta hU hg hG ht
 61219    rw [cutoff_response_equals_site P q hP] at hl
 61220    rw [past_zero_limit_iff _ _ hl,gibbs_response_null_stress (siteW q) (g x) (gInv x) (w x) d hn]
 61221    change -Real.pi*tensorQuad (covectorStressField g gInv w (gibbsCoupling (siteW q)) x) d+
 61222      eta*tensorQuad (coordinateRicci Gamma x) d/2=0 ↔ _
 61223    constructor <;> intro hh <;> nlinarith only [hh]
 61224  
 61225  theorem cutoff_flat_heat_matching (P : SiteProfile) (q : ℝ) (hP : ∀ n, P.w n=q) (N : ℕ) :
 61226      Tendsto (fun t => microscopicHeatError
 61227        (quadraticGibbsCurve (towerW P N) (towerW_pos P N) (towerW_sum P N)
 61228          (cutoffFrequency (covectorRead (constantTimeCovector 0) horizonControlDirection) N))
 61229        1 (constructedHeat flatConstructedScreen (gibbsFlatMatter (siteW q)) 1 isOpen_univ
 61230          (frame_metric_smooth univ flatSolder flat_solder_smooth)
 61231          (fun i j => (gibbs_flat_matter_smooth (siteW q) i j).differentiableOn (by simp))) t/t^2)
 61232        (𝓝[<] 0) (𝓝 0) :=
 61233    cutoff_heat_matching flatConstructedScreen (inverseFrameMetricField flatSolder) constantTimeCovector
 61234      P q hP N 1 isOpen_univ (frame_metric_smooth univ flatSolder flat_solder_smooth)
 61235      (fun i j => (gibbs_flat_matter_smooth (siteW q) i j).differentiableOn (by simp)) flat_control_null
 61236  
 61237  theorem cutoff_flat_area_not_matching (P : SiteProfile) (q : ℝ) (hP : ∀ n, P.w n=q)
 61238      (hq : q≠1/2) (N : ℕ) (eta : ℝ) :
 61239      ¬Tendsto (fun t => microscopicAreaError
 61240        (quadraticGibbsCurve (towerW P N) (towerW_pos P N) (towerW_sum P N)
 61241          (cutoffFrequency (covectorRead (constantTimeCovector 0) horizonControlDirection) N))
````
