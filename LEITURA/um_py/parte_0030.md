<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 30 de 542 · reading edition, part 30 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 35.698 a 36.972 do um.py; bytes [2152341, 2223363) da fonte (o original exato desta faixa: `curl -L -r 2152341-2223362 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0029.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0031.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0030.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 35698  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 35699  --     da area (9/10 vs 1377/1250 no 2o par).
 35700  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 35701  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 35702  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 35703  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 35704  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 35705  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 35706  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 35707  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 35708  -- ---------------------------------------------------------------------
 35709  import TGLExt.BoundedGraphOperator
 35710  import TGLExt.ContinuousModularMultipliers
 35711  import Mathlib.MeasureTheory.Measure.Typeclasses.NoAtoms
 35712  
 35713  set_option autoImplicit false
 35714  set_option maxHeartbeats 1200000
 35715  
 35716  namespace ChatgptAudit.Continuous049
 35717  
 35718  open MeasureTheory Filter Set
 35719  open scoped ENNReal
 35720  noncomputable section
 35721  
 35722  /-- The very same partial operator defined by the bounded graph coordinates. -/
 35723  def continuousModularOperator (c : ℝ) : SpectralHilbert →ₗ.[ℂ] SpectralHilbert :=
 35724    boundedGraphOperator (spectralA c) (spectralB c) (spectralA_injective c)
 35725  
 35726  theorem continuous_modular_domain_dense (c : ℝ) :
 35727      Dense ((continuousModularOperator c).domain : Set SpectralHilbert) :=
 35728    bounded_graph_domain_dense (spectralA c) (spectralB c) (spectralA_injective c)
 35729      (spectralA_selfadjoint c)
 35730  
 35731  theorem continuous_modular_closed (c : ℝ) : (continuousModularOperator c).IsClosed :=
 35732    bounded_graph_closed (spectralA c) (spectralB c) (spectralA_injective c)
 35733      (spectralAB_commute c) (spectralAB_square_sum c)
 35734  
 35735  theorem continuous_modular_selfadjoint (c : ℝ) : IsSelfAdjoint (continuousModularOperator c) :=
 35736    bounded_graph_selfadjoint (spectralA c) (spectralB c) (spectralA_injective c)
 35737      (spectralA_selfadjoint c) (spectralB_selfadjoint c)
 35738      (spectralAB_commute c) (spectralAB_square_sum c)
 35739  
 35740  theorem continuous_modular_positive (c : ℝ) (f : (continuousModularOperator c).domain) :
 35741      0 ≤ (inner ℂ (f : SpectralHilbert) (continuousModularOperator c f)).re :=
 35742    bounded_graph_positive (spectralA c) (spectralB c) (spectralA_injective c)
 35743      (spectralAB_quadratic_nonneg c) f
 35744  
 35745  /-- Equality of the graph with multiplication by exp(-cξ), in L² equivalence classes. -/
 35746  theorem continuous_modular_graph_iff (c : ℝ) (f g : SpectralHilbert) :
 35747      (f,g) ∈ (continuousModularOperator c).graph ↔
 35748        g =ᵐ[volume] fun x => (Real.exp (-c * x) : ℂ) * f x := by
 35749    change (f,g) ∈ (boundedGraphOperator (spectralA c) (spectralB c)
 35750      (spectralA_injective c)).graph ↔ _
 35751    rw [bounded_graph_equation_iff (spectralA c) (spectralB c) (spectralA_injective c)
 35752      (spectralAB_commute c) (spectralAB_square_sum c)]
 35753    constructor
 35754    · intro hfg
 35755      filter_upwards [spectralB_ae c f, spectralA_ae c g] with x hb ha
 35756      have he := congrArg (fun u : SpectralHilbert => u x) hfg
 35757      rw [hb, ha] at he
 35758      have hn : (spectralWeightA c x : ℂ) ≠ 0 := by
 35759        exact_mod_cast ne_of_gt (spectral_weightA_pos c x)
 35760      have hr : (spectralWeightB c x : ℂ) =
 35761          (Real.exp (-c * x) : ℂ) * (spectralWeightA c x : ℂ) := by
 35762        exact_mod_cast spectral_weight_ratio c x
 35763      apply mul_left_cancel₀ hn
 35764      calc
 35765        (spectralWeightA c x : ℂ) * g x = (spectralWeightB c x : ℂ) * f x := he.symm
 35766        _ = (spectralWeightA c x : ℂ) * ((Real.exp (-c * x) : ℂ) * f x) := by
 35767          rw [hr]
 35768          ring
 35769    · intro hfg
 35770      apply Lp.ext
 35771      filter_upwards [spectralB_ae c f, spectralA_ae c g, hfg] with x hb ha hg
 35772      rw [hb, ha, hg]
 35773      have hr : (spectralWeightB c x : ℂ) =
 35774          (Real.exp (-c * x) : ℂ) * (spectralWeightA c x : ℂ) := by
 35775        exact_mod_cast spectral_weight_ratio c x
 35776      rw [hr]
 35777      ring
 35778  
 35779  theorem continuous_modular_apply_ae (c : ℝ) (f : (continuousModularOperator c).domain) :
 35780      continuousModularOperator c f =ᵐ[volume]
 35781        fun x => (Real.exp (-c * x) : ℂ) * (f : SpectralHilbert) x :=
 35782    (continuous_modular_graph_iff c _ _).mp ((continuousModularOperator c).mem_graph f)
 35783  
 35784  /-- Domain membership is proved equivalent to the integrability of the weighted function. -/
 35785  theorem continuous_modular_domain_iff (c : ℝ) (f : SpectralHilbert) :
 35786      f ∈ (continuousModularOperator c).domain ↔
 35787        MemLp (fun x => (Real.exp (-c * x) : ℂ) * f x) 2 (volume : Measure ℝ) := by
 35788    constructor
 35789    · intro hf
 35790      exact (Lp.memLp (continuousModularOperator c ⟨f,hf⟩)).ae_eq
 35791        (continuous_modular_apply_ae c ⟨f,hf⟩)
 35792    · intro hf
 35793      have hg : (f, hf.toLp _) ∈ (continuousModularOperator c).graph :=
 35794        (continuous_modular_graph_iff c f (hf.toLp _)).mpr hf.coeFn_toLp
 35795      exact LinearPMap.mem_domain_of_mem_graph hg
 35796  
 35797  theorem continuous_weight_fiber_subsingleton (c : ℝ) (hc : c ≠ 0) (z : ℂ) :
 35798      ({x : ℝ | (Real.exp (-c * x) : ℂ) = z} : Set ℝ).Subsingleton := by
 35799    intro x hx y hy
 35800    have he : Real.exp (-c * x) = Real.exp (-c * y) :=
 35801      Complex.ofReal_injective (hx.trans hy.symm)
 35802    have hm : -c * x = -c * y := Real.exp_injective he
 35803    exact mul_left_cancel₀ (neg_ne_zero.mpr hc) hm
 35804  
 35805  /-- Every eigenvalue fiber is null, including for arbitrary complex candidate eigenvalues. -/
 35806  theorem continuous_weight_fiber_null (c : ℝ) (hc : c ≠ 0) (z : ℂ) :
 35807      (volume : Measure ℝ) {x : ℝ | (Real.exp (-c * x) : ℂ) = z} = 0 :=
 35808    (continuous_weight_fiber_subsingleton c hc z).measure_zero volume
 35809  
 35810  theorem continuous_modular_no_eigen (c : ℝ) (hc : c ≠ 0) (z : ℂ)
 35811      (f : (continuousModularOperator c).domain)
 35812      (hf : continuousModularOperator c f = z • (f : SpectralHilbert)) :
 35813      (f : SpectralHilbert) = 0 := by
 35814    apply Lp.eq_zero_iff_ae_eq_zero.mpr
 35815    have hn : ∀ᵐ x : ℝ ∂volume, (Real.exp (-c * x) : ℂ) ≠ z :=
 35816      (continuous_weight_fiber_subsingleton c hc z).countable.ae_notMem volume
 35817    have he := continuous_modular_apply_ae c f
 35818    rw [hf] at he
 35819    filter_upwards [he, Lp.coeFn_smul z (f : SpectralHilbert), hn] with x hx hs hne
 35820    change (f : SpectralHilbert) x = 0
 35821    have hm : ((Real.exp (-c * x) : ℂ) - z) * (f : SpectralHilbert) x = 0 := by
 35822      rw [hs] at hx
 35823      change z * (f : SpectralHilbert) x =
 35824        (Real.exp (-c * x) : ℂ) * (f : SpectralHilbert) x at hx
 35825      rw [sub_mul, ← hx, sub_self]
 35826    exact (mul_eq_zero.mp hm).resolve_left (sub_ne_zero.mpr hne)
 35827  
 35828  /-- At c=0 the construction is the identity, with its full domain. -/
 35829  theorem continuous_modular_zero_graph (f : SpectralHilbert) :
 35830      (f,f) ∈ (continuousModularOperator 0).graph := by
 35831    apply (continuous_modular_graph_iff 0 f f).mpr
 35832    filter_upwards [] with x
 35833    simp
 35834  
 35835  theorem continuous_modular_zero_domain : (continuousModularOperator 0).domain = ⊤ := by
 35836    apply top_unique
 35837    intro f _
 35838    exact LinearPMap.mem_domain_of_mem_graph (continuous_modular_zero_graph f)
 35839  
 35840  theorem continuous_modular_zero_apply (f : (continuousModularOperator 0).domain) :
 35841      continuousModularOperator 0 f = (f : SpectralHilbert) := by
 35842    apply Lp.ext
 35843    have h := continuous_modular_apply_ae 0 f
 35844    filter_upwards [h] with x hx
 35845    simpa using hx
 35846  
 35847  #print axioms continuousModularOperator
 35848  #print axioms continuous_modular_domain_dense
 35849  #print axioms continuous_modular_closed
 35850  #print axioms continuous_modular_selfadjoint
 35851  #print axioms continuous_modular_positive
 35852  #print axioms continuous_modular_graph_iff
 35853  #print axioms continuous_modular_apply_ae
 35854  #print axioms continuous_modular_domain_iff
 35855  #print axioms continuous_weight_fiber_subsingleton
 35856  #print axioms continuous_weight_fiber_null
 35857  #print axioms continuous_modular_no_eigen
 35858  #print axioms continuous_modular_zero_graph
 35859  #print axioms continuous_modular_zero_domain
 35860  #print axioms continuous_modular_zero_apply
 35861  
 35862  end
 35863  end ChatgptAudit.Continuous049
 35864  ''',
 35865      "TGLExt/ContinuousModularStandardSubspace.lean":
 35866  r'''-- ---------------------------------------------------------------------
 35867  -- PEDRA DA BANCADA CHATGPT — ENTREGA_049 (06-07/09/2026), transposta em 07/09/2026
 35868  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 35869  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 35870  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 35871  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 35872  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 35873  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 35874  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 35875  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 35876  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 35877  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 35878  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 35879  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 35880  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 35881  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 35882  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 35883  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 35884  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 35885  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 35886  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 35887  --     da area (9/10 vs 1377/1250 no 2o par).
 35888  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 35889  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 35890  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 35891  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 35892  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 35893  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 35894  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 35895  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 35896  -- ---------------------------------------------------------------------
 35897  import TGLExt.BoundedGraphStandardSubspace
 35898  import TGLExt.ContinuousModularDomain
 35899  
 35900  set_option autoImplicit false
 35901  set_option maxHeartbeats 800000
 35902  
 35903  namespace ChatgptAudit.Continuous049
 35904  open Complex ClosedSubmodule MeasureTheory Filter
 35905  noncomputable section
 35906  
 35907  /-- The concrete densely defined anti-linear Tomita map. -/
 35908  def continuousModularTomita (c : ℝ) :
 35909      (continuousModularOperator c).domain →ₛₗ[starRingEnd ℂ] SpectralHilbert :=
 35910    boundedGraphTomita (spectralA c) (spectralB c) (spectralA_injective c) spectralJ
 35911  
 35912  /-- A standard real subspace of Lebesgue L² built from explicit multipliers. -/
 35913  def continuousStandardSubspace (c : ℝ) : StandardSubspace SpectralHilbert :=
 35914    boundedGraphStandardSubspace (spectralA c) (spectralB c) (spectralA_injective c)
 35915      (spectralA_selfadjoint c) (spectralAB_commute c) (spectralAB_square_sum c)
 35916      spectralJ spectralJ_involutive (spectralJB_eq_AJ c)
 35917  
 35918  theorem continuous_tomita_domain_dense (c : ℝ) :
 35919      Dense ((continuousModularOperator c).domain : Set SpectralHilbert) :=
 35920    bounded_graph_domain_dense (spectralA c) (spectralB c) (spectralA_injective c)
 35921      (spectralA_selfadjoint c)
 35922  
 35923  theorem continuous_tomita_closed (c : ℝ) :
 35924      IsClosed (Set.range (fun f : (continuousModularOperator c).domain =>
 35925        ((f : SpectralHilbert), continuousModularTomita c f))) :=
 35926    bounded_graph_tomita_closed (spectralA c) (spectralB c) (spectralA_injective c)
 35927      (spectralAB_commute c) (spectralAB_square_sum c) spectralJ spectralJ_involutive
 35928  
 35929  theorem continuous_tomita_maps_domain (c : ℝ) (f : (continuousModularOperator c).domain) :
 35930      continuousModularTomita c f ∈ (continuousModularOperator c).domain :=
 35931    bounded_graph_tomita_maps_domain (spectralA c) (spectralB c) (spectralA_injective c)
 35932      spectralJ (spectralJB_eq_AJ c) f
 35933  
 35934  theorem continuous_tomita_involutive (c : ℝ) (f : (continuousModularOperator c).domain) :
 35935      continuousModularTomita c
 35936        ⟨continuousModularTomita c f, continuous_tomita_maps_domain c f⟩ = (f : SpectralHilbert) :=
 35937    bounded_graph_tomita_involutive (spectralA c) (spectralB c) (spectralA_injective c)
 35938      spectralJ spectralJ_involutive (spectralJB_eq_AJ c) f
 35939  
 35940  theorem continuous_J_tomita_eq_modular (c : ℝ) (f : (continuousModularOperator c).domain) :
 35941      spectralJ (continuousModularTomita c f) = continuousModularOperator c f :=
 35942    bounded_graph_J_tomita (spectralA c) (spectralB c) (spectralA_injective c)
 35943      spectralJ spectralJ_involutive f
 35944  
 35945  theorem continuous_standard_fixed_iff (c : ℝ) (f : SpectralHilbert) :
 35946      f ∈ (continuousStandardSubspace c).toClosedSubmodule ↔
 35947        ∃ hf : f ∈ (continuousModularOperator c).domain,
 35948          continuousModularTomita c ⟨f, hf⟩ = f := Iff.rfl
 35949  
 35950  theorem continuous_domain_iff_standard_sum (c : ℝ) (f : SpectralHilbert) :
 35951      f ∈ (continuousModularOperator c).domain ↔
 35952        ∃ h k : SpectralHilbert,
 35953          h ∈ (continuousStandardSubspace c).toClosedSubmodule ∧
 35954          k ∈ (continuousStandardSubspace c).toClosedSubmodule ∧ f = h + I • k :=
 35955    mem_domain_iff_fixed_sum (continuousModularOperator c).domain (continuousModularTomita c)
 35956      (continuous_tomita_maps_domain c) (continuous_tomita_involutive c) f
 35957  
 35958  theorem continuous_tomita_decomposition (c : ℝ) (f : (continuousModularOperator c).domain) :
 35959      ∃ h k : SpectralHilbert,
 35960        h ∈ (continuousStandardSubspace c).toClosedSubmodule ∧
 35961        k ∈ (continuousStandardSubspace c).toClosedSubmodule ∧
 35962        (f : SpectralHilbert) = h + I • k ∧ continuousModularTomita c f = h - I • k :=
 35963    domain_fixed_decomposition (continuousModularOperator c).domain (continuousModularTomita c)
 35964      (continuous_tomita_maps_domain c) (continuous_tomita_involutive c) f
 35965  
 35966  /-- The Tomita map is explicit almost everywhere on its weighted L² domain. -/
 35967  theorem continuous_tomita_apply_ae (c : ℝ) (f : (continuousModularOperator c).domain) :
 35968      continuousModularTomita c f =ᵐ[volume]
 35969        fun x => (Real.exp (c * x) : ℂ) * star ((f : SpectralHilbert) (-x)) := by
 35970    have hr := (Measure.measurePreserving_neg (volume : Measure ℝ)).quasiMeasurePreserving.ae
 35971      (continuous_modular_apply_ae c f)
 35972    filter_upwards [spectralJ_ae (continuousModularOperator c f), hr] with x hx hy
 35973    change (spectralJ (continuousModularOperator c f)) x =
 35974      (Real.exp (c * x) : ℂ) * star ((f : SpectralHilbert) (-x))
 35975    rw [hx]
 35976    simpa only [star_mul, Complex.star_def, Complex.conj_ofReal, neg_mul_neg, mul_comm]
 35977      using congrArg star hy
 35978  
 35979  theorem continuous_tomita_zero_apply (f : (continuousModularOperator 0).domain) :
 35980      continuousModularTomita 0 f = spectralJ (f : SpectralHilbert) :=
 35981    congrArg spectralJ (continuous_modular_zero_apply f)
 35982  
 35983  #print axioms continuousModularTomita
 35984  #print axioms continuousStandardSubspace
 35985  #print axioms continuous_tomita_domain_dense
 35986  #print axioms continuous_tomita_closed
 35987  #print axioms continuous_tomita_maps_domain
 35988  #print axioms continuous_tomita_involutive
 35989  #print axioms continuous_J_tomita_eq_modular
 35990  #print axioms continuous_standard_fixed_iff
 35991  #print axioms continuous_domain_iff_standard_sum
 35992  #print axioms continuous_tomita_decomposition
 35993  #print axioms continuous_tomita_apply_ae
 35994  #print axioms continuous_tomita_zero_apply
 35995  
 35996  end
 35997  end ChatgptAudit.Continuous049
 35998  ''',
 35999      "TGLExt/GenericAntilinearAdjoint.lean":
 36000  r'''-- ---------------------------------------------------------------------
 36001  -- PEDRA DA BANCADA CHATGPT — ENTREGA_050 (06-07/09/2026), transposta em 07/09/2026
 36002  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 36003  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 36004  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 36005  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 36006  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 36007  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 36008  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 36009  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 36010  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 36011  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 36012  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 36013  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 36014  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 36015  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 36016  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 36017  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 36018  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 36019  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 36020  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 36021  --     da area (9/10 vs 1377/1250 no 2o par).
 36022  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 36023  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 36024  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 36025  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 36026  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 36027  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 36028  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 36029  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 36030  -- ---------------------------------------------------------------------
 36031  import Mathlib.Analysis.InnerProductSpace.LinearPMap
 36032  import Mathlib.Analysis.InnerProductSpace.LinearMap
 36033  import Mathlib.Tactic
 36034  
 36035  set_option autoImplicit false
 36036  
 36037  namespace ChatgptAudit.Continuous050
 36038  open Complex
 36039  noncomputable section
 36040  
 36041  variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
 36042  
 36043  /-- The inner product identity follows from semilinearity and the norm, by polarization. -/
 36044  theorem antiunitary_inner_conj (J : H ≃ₛₗᵢ[starRingEnd ℂ] H) (x y : H) :
 36045      inner ℂ (J x) (J y) = star (inner ℂ x y) := by
 36046    have hp : ‖J x + J y‖ = ‖x + y‖ := by
 36047      rw [← map_add, J.norm_map]
 36048    have hm : ‖J x - J y‖ = ‖x - y‖ := by
 36049      rw [← map_sub, J.norm_map]
 36050    have hip : ‖J x + I • J y‖ = ‖x - I • y‖ := by
 36051      conv_rhs => rw [← J.norm_map (x - I • y)]
 36052      rw [map_sub, map_smulₛₗ]
 36053      simp
 36054    have him : ‖J x - I • J y‖ = ‖x + I • y‖ := by
 36055      conv_rhs => rw [← J.norm_map (x + I • y)]
 36056      rw [map_add, map_smulₛₗ]
 36057      simp [sub_eq_add_neg]
 36058    rw [inner_eq_sum_norm_sq_div_four, inner_eq_sum_norm_sq_div_four]
 36059    simp only [RCLike.I_to_complex, hp, hm, hip, him]
 36060    simp
 36061    ring
 36062  
 36063  theorem antiunitary_pairing_flip (J : H ≃ₛₗᵢ[starRingEnd ℂ] H)
 36064      (hJ : Function.Involutive J) (x y : H) :
 36065      inner ℂ (J x) y = inner ℂ (J y) x := by
 36066    have h := antiunitary_inner_conj J x (J y)
 36067    rw [hJ y] at h
 36068    change inner ℂ (J x) y = (starRingEnd ℂ) (inner ℂ x (J y)) at h
 36069    simpa only [inner_conj_symm] using h
 36070  
 36071  /-- The antilinear partial map S=JT has exactly the domain of T. -/
 36072  def genericTomita (T : H →ₗ.[ℂ] H) (J : H ≃ₛₗᵢ[starRingEnd ℂ] H) :
 36073      H →ₛₗ.[starRingEnd ℂ] H where
 36074    domain := T.domain
 36075    toFun := J.toLinearEquiv.toLinearMap.comp T.toFun
 36076  
 36077  theorem generic_tomita_apply (T : H →ₗ.[ℂ] H)
 36078      (J : H ≃ₛₗᵢ[starRingEnd ℂ] H) (x : T.domain) :
 36079      genericTomita T J x = J (T x) := rfl
 36080  
 36081  /-- The candidate domain is later proved to equal the full adjoint domain. -/
 36082  def genericAdjointDomain (T : H →ₗ.[ℂ] H)
 36083      (J : H ≃ₛₗᵢ[starRingEnd ℂ] H) : Submodule ℂ H :=
 36084    T.domain.comap J.toLinearEquiv.toLinearMap
 36085  
 36086  def genericAdjointInput (T : H →ₗ.[ℂ] H)
 36087      (J : H ≃ₛₗᵢ[starRingEnd ℂ] H) :
 36088      genericAdjointDomain T J →ₛₗ[starRingEnd ℂ] T.domain :=
 36089    ((J.toLinearEquiv.toLinearMap.domRestrict (genericAdjointDomain T J)).codRestrict
 36090      T.domain (fun y => y.property))
 36091  
 36092  theorem generic_adjoint_input_coe (T : H →ₗ.[ℂ] H)
 36093      (J : H ≃ₛₗᵢ[starRingEnd ℂ] H) (y : genericAdjointDomain T J) :
 36094      (genericAdjointInput T J y : H) = J (y : H) := rfl
 36095  
 36096  /-- This partial map is identified as the maximal antilinear adjoint when T is self-adjoint. -/
 36097  def genericTomitaAdjoint (T : H →ₗ.[ℂ] H)
 36098      (J : H ≃ₛₗᵢ[starRingEnd ℂ] H) : H →ₛₗ.[starRingEnd ℂ] H where
 36099    domain := genericAdjointDomain T J
 36100    toFun := T.toFun.comp (genericAdjointInput T J)
 36101  
 36102  theorem generic_tomita_adjoint_apply (T : H →ₗ.[ℂ] H)
 36103      (J : H ≃ₛₗᵢ[starRingEnd ℂ] H) (y : genericAdjointDomain T J) :
 36104      genericTomitaAdjoint T J y = T (genericAdjointInput T J y) := rfl
 36105  
 36106  theorem generic_pairing_with_J (T : H →ₗ.[ℂ] H)
 36107      (J : H ≃ₛₗᵢ[starRingEnd ℂ] H) (hJ : Function.Involutive J)
 36108      (x : T.domain) (y : H) :
 36109      inner ℂ (genericTomita T J x) y = inner ℂ (J y) (T x) :=
 36110    antiunitary_pairing_flip J hJ (T x) y
 36111  
 36112  /-- Adjoint convention: the representative lies in the first inner-product argument. -/
 36113  theorem generic_adjoint_pairing [CompleteSpace H] (T : H →ₗ.[ℂ] H)
 36114      (hT : IsSelfAdjoint T) (J : H ≃ₛₗᵢ[starRingEnd ℂ] H)
 36115      (hJ : Function.Involutive J) (x : T.domain) (y : genericAdjointDomain T J) :
 36116      inner ℂ (genericTomita T J x) (y : H) =
 36117        inner ℂ (genericTomitaAdjoint T J y) (x : H) := by
 36118    have hs : T.IsFormalAdjoint T := by
 36119      have h := LinearPMap.adjoint_isFormalAdjoint (T := T) hT.dense_domain
 36120      simpa only [LinearPMap.isSelfAdjoint_def.mp hT] using h
 36121    rw [generic_pairing_with_J T J hJ]
 36122    exact (hs (genericAdjointInput T J y) x).symm
 36123  
 36124  /-- Maximality uses the actual Mathlib adjoint, not only the formal pairing identity. -/
 36125  theorem generic_adjoint_maximal [CompleteSpace H] (T : H →ₗ.[ℂ] H)
 36126      (hT : IsSelfAdjoint T) (J : H ≃ₛₗᵢ[starRingEnd ℂ] H)
 36127      (hJ : Function.Involutive J) {y z : H}
 36128      (h : ∀ x : T.domain,
 36129        inner ℂ (genericTomita T J x) y = inner ℂ z (x : H)) :
 36130      ∃ hy : y ∈ genericAdjointDomain T J, genericTomitaAdjoint T J ⟨y, hy⟩ = z := by
 36131    have hadj : J y ∈ (LinearPMap.adjoint T).domain := by
 36132      apply LinearPMap.mem_adjoint_domain_of_exists
 36133      refine ⟨z, fun x => ?_⟩
 36134      rw [← h x, generic_pairing_with_J T J hJ]
 36135    have hy : y ∈ genericAdjointDomain T J := by
 36136      change J y ∈ T.domain
 36137      rwa [LinearPMap.isSelfAdjoint_def.mp hT] at hadj
 36138    refine ⟨hy, ?_⟩
 36139    apply hT.dense_domain.eq_of_inner_left ℂ
 36140    intro x hx
 36141    exact (generic_adjoint_pairing T hT J hJ ⟨x, hx⟩ ⟨y, hy⟩).symm.trans (h ⟨x, hx⟩)
 36142  
 36143  theorem generic_adjoint_domain_iff [CompleteSpace H] (T : H →ₗ.[ℂ] H)
 36144      (hT : IsSelfAdjoint T) (J : H ≃ₛₗᵢ[starRingEnd ℂ] H)
 36145      (hJ : Function.Involutive J) (y : H) :
 36146      y ∈ genericAdjointDomain T J ↔ ∃ z : H, ∀ x : T.domain,
 36147        inner ℂ (genericTomita T J x) y = inner ℂ z (x : H) := by
 36148    constructor
 36149    · intro hy
 36150      exact ⟨genericTomitaAdjoint T J ⟨y, hy⟩,
 36151        fun x => generic_adjoint_pairing T hT J hJ x ⟨y, hy⟩⟩
 36152    · rintro ⟨z, hz⟩
 36153      exact (generic_adjoint_maximal T hT J hJ hz).choose
 36154  
 36155  /-- The composition domain is paid explicitly; no invariance of all of D(T) is assumed. -/
 36156  theorem generic_composition_domain (T : H →ₗ.[ℂ] H)
 36157      (J : H ≃ₛₗᵢ[starRingEnd ℂ] H) (hJ : Function.Involutive J) (x : T.domain) :
 36158      genericTomita T J x ∈ genericAdjointDomain T J ↔ T x ∈ T.domain := by
 36159    change J (J (T x)) ∈ T.domain ↔ T x ∈ T.domain
 36160    rw [hJ]
 36161  
 36162  theorem generic_adjoint_comp (T : H →ₗ.[ℂ] H)
 36163      (J : H ≃ₛₗᵢ[starRingEnd ℂ] H) (hJ : Function.Involutive J)
 36164      (x : T.domain) (hx : T x ∈ T.domain) :
 36165      genericTomitaAdjoint T J
 36166        ⟨genericTomita T J x, (generic_composition_domain T J hJ x).mpr hx⟩ =
 36167        T ⟨T x, hx⟩ := by
 36168    change T (genericAdjointInput T J
 36169      ⟨genericTomita T J x, (generic_composition_domain T J hJ x).mpr hx⟩) = T ⟨T x, hx⟩
 36170    congr 1
 36171    apply Subtype.ext
 36172    exact hJ (T x)
 36173  
 36174  #print axioms antiunitary_inner_conj
 36175  #print axioms antiunitary_pairing_flip
 36176  #print axioms genericTomita
 36177  #print axioms generic_tomita_apply
 36178  #print axioms genericAdjointDomain
 36179  #print axioms genericAdjointInput
 36180  #print axioms generic_adjoint_input_coe
 36181  #print axioms genericTomitaAdjoint
 36182  #print axioms generic_tomita_adjoint_apply
 36183  #print axioms generic_pairing_with_J
 36184  #print axioms generic_adjoint_pairing
 36185  #print axioms generic_adjoint_maximal
 36186  #print axioms generic_adjoint_domain_iff
 36187  #print axioms generic_composition_domain
 36188  #print axioms generic_adjoint_comp
 36189  
 36190  end
 36191  end ChatgptAudit.Continuous050
 36192  ''',
 36193      "TGLExt/ContinuousModularSquare.lean":
 36194  r'''-- ---------------------------------------------------------------------
 36195  -- PEDRA DA BANCADA CHATGPT — ENTREGA_050 (06-07/09/2026), transposta em 07/09/2026
 36196  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 36197  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 36198  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 36199  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 36200  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 36201  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 36202  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 36203  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 36204  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 36205  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 36206  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 36207  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 36208  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 36209  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 36210  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 36211  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 36212  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 36213  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 36214  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 36215  --     da area (9/10 vs 1377/1250 no 2o par).
 36216  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 36217  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 36218  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 36219  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 36220  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 36221  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 36222  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 36223  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 36224  -- ---------------------------------------------------------------------
 36225  import TGLExt.ContinuousModularDomain
 36226  
 36227  set_option autoImplicit false
 36228  set_option maxHeartbeats 1200000
 36229  
 36230  namespace ChatgptAudit.Continuous050
 36231  
 36232  open MeasureTheory Filter Set
 36233  open ChatgptAudit.Continuous049
 36234  open scoped ENNReal
 36235  noncomputable section
 36236  
 36237  /-- The actual domain of two successive applications, with no invariance assumption. -/
 36238  def partialSquareDomain {H : Type*} [AddCommGroup H] [Module ℂ H]
 36239      (T : H →ₗ.[ℂ] H) : Submodule ℂ H where
 36240    carrier := {f | ∃ hf : f ∈ T.domain,
 36241      T ⟨f,hf⟩ ∈ T.domain}
 36242    zero_mem' := by
 36243      refine ⟨T.domain.zero_mem, ?_⟩
 36244      change T 0 ∈ T.domain
 36245      rw [LinearPMap.map_zero]
 36246      exact T.domain.zero_mem
 36247    add_mem' := by
 36248      rintro f g ⟨hf,hTf⟩ ⟨hg,hTg⟩
 36249      refine ⟨T.domain.add_mem hf hg, ?_⟩
 36250      change T
 36251        ((⟨f,hf⟩ : T.domain) + ⟨g,hg⟩) ∈ _
 36252      rw [LinearPMap.map_add]
 36253      exact T.domain.add_mem hTf hTg
 36254    smul_mem' := by
 36255      rintro z f ⟨hf,hTf⟩
 36256      refine ⟨T.domain.smul_mem z hf, ?_⟩
 36257      change T
 36258        (z • (⟨f,hf⟩ : T.domain)) ∈ _
 36259      rw [LinearPMap.map_smul]
 36260      exact T.domain.smul_mem z hTf
 36261  
 36262  /-- Specialization of the genuine composition domain to the continuous model. -/
 36263  def continuousModularSquareDomain (c : ℝ) : Submodule ℂ SpectralHilbert :=
 36264    partialSquareDomain (continuousModularOperator c)
 36265  
 36266  /-- Inclusion of the composition domain into the domain of its first application. -/
 36267  def continuousModularSquareInput (c : ℝ) :
 36268      continuousModularSquareDomain c →ₗ[ℂ] (continuousModularOperator c).domain :=
 36269    Submodule.inclusion (fun _ hf => hf.choose)
 36270  
 36271  /-- T_c composed with itself on the domain on which both applications exist. -/
 36272  def continuousModularSquare (c : ℝ) : SpectralHilbert →ₗ.[ℂ] SpectralHilbert where
 36273    domain := continuousModularSquareDomain c
 36274    toFun := (continuousModularOperator c).toFun.comp
 36275      (((continuousModularOperator c).toFun.comp (continuousModularSquareInput c)).codRestrict
 36276        (continuousModularOperator c).domain (fun f => f.property.choose_spec))
 36277  
 36278  theorem continuous_modular_square_domain_iff (c : ℝ) (f : SpectralHilbert) :
 36279      f ∈ (continuousModularSquare c).domain ↔
 36280        ∃ hf : f ∈ (continuousModularOperator c).domain,
 36281          continuousModularOperator c ⟨f,hf⟩ ∈ (continuousModularOperator c).domain :=
 36282    Iff.rfl
 36283  
 36284  theorem continuous_modular_square_apply (c : ℝ)
 36285      (f : (continuousModularSquare c).domain) :
 36286      continuousModularSquare c f =
 36287        continuousModularOperator c
 36288          ⟨continuousModularOperator c ⟨(f : SpectralHilbert), f.property.choose⟩,
 36289            f.property.choose_spec⟩ := rfl
 36290  
 36291  theorem continuous_modular_square_graph_iff (c : ℝ) (f g : SpectralHilbert) :
 36292      (f,g) ∈ (continuousModularSquare c).graph ↔
 36293        ∃ h : SpectralHilbert, (f,h) ∈ (continuousModularOperator c).graph ∧
 36294          (h,g) ∈ (continuousModularOperator c).graph := by
 36295    rw [LinearPMap.mem_graph_iff]
 36296    constructor
 36297    · rintro ⟨x,hx,hy⟩
 36298      let u : (continuousModularOperator c).domain := ⟨x, x.property.choose⟩
 36299      let v : (continuousModularOperator c).domain :=
 36300        ⟨continuousModularOperator c u, x.property.choose_spec⟩
 36301      refine ⟨continuousModularOperator c u, ?_, ?_⟩
 36302      · rw [LinearPMap.mem_graph_iff]
 36303        exact ⟨u,hx,rfl⟩
 36304      · rw [LinearPMap.mem_graph_iff]
 36305        exact ⟨v,rfl,hy⟩
 36306    · rintro ⟨h,hfh,hhg⟩
 36307      rw [LinearPMap.mem_graph_iff] at hfh hhg
 36308      obtain ⟨u,hu,hTu⟩ := hfh
 36309      obtain ⟨v,hv,hTv⟩ := hhg
 36310      dsimp only [Prod.fst, Prod.snd] at hu hTu hv hTv
 36311      have hTuD : continuousModularOperator c u ∈ (continuousModularOperator c).domain := by
 36312        rw [hTu, ← hv]
 36313        exact v.property
 36314      let x : (continuousModularSquare c).domain :=
 36315        ⟨u, ⟨u.property,hTuD⟩⟩
 36316      refine ⟨x,hu,?_⟩
 36317      change continuousModularOperator c ⟨continuousModularOperator c u,hTuD⟩ = g
 36318      have he : (⟨continuousModularOperator c u,hTuD⟩ :
 36319          (continuousModularOperator c).domain) = v :=
 36320        Subtype.ext (hTu.trans hv.symm)
 36321      rw [he]
 36322      exact hTv
 36323  
 36324  theorem continuous_weight_double (c x : ℝ) :
 36325      Real.exp (-(2*c) * x) = Real.exp (-c * x) ^ 2 := by
 36326    rw [pow_two, ← Real.exp_add]
 36327    congr 1
 36328    ring
 36329  
 36330  theorem continuous_weight_double_complex (c x : ℝ) :
 36331      (Real.exp (-(2*c) * x) : ℂ) =
 36332        (Real.exp (-c * x) : ℂ) * (Real.exp (-c * x) : ℂ) := by
 36333    exact_mod_cast (continuous_weight_double c x).trans (pow_two _)
 36334  
 36335  /-- A pointwise bound that proves the missing inclusion of domains. -/
 36336  theorem continuous_weight_half_norm_le (c x : ℝ) (z : ℂ) :
 36337      ‖(Real.exp (-c*x) : ℂ) * z‖ ≤
 36338        ‖z‖ + ‖(Real.exp (-(2*c)*x) : ℂ) * z‖ := by
 36339    simp only [norm_mul, Complex.norm_real, Real.norm_eq_abs, Real.abs_exp]
 36340    rw [continuous_weight_double]
 36341    have h : Real.exp (-c*x) ≤ 1 + Real.exp (-c*x)^2 := by
 36342      nlinarith [sq_nonneg (Real.exp (-c*x) - 1/2)]
 36343    calc
 36344      _ ≤ (1 + Real.exp (-c*x)^2) * ‖z‖ :=
 36345        mul_le_mul_of_nonneg_right h (norm_nonneg z)
 36346      _ = ‖z‖ + Real.exp (-c*x)^2 * ‖z‖ := by ring
 36347  
 36348  /-- The input is arbitrary in H; membership in D_c is a conclusion. -/
 36349  theorem continuous_modular_double_domain_le (c : ℝ) :
 36350      (continuousModularOperator (2*c)).domain ≤ (continuousModularOperator c).domain := by
 36351    intro f hf
 36352    apply (continuous_modular_domain_iff c f).mpr
 36353    have h2 := (continuous_modular_domain_iff (2*c) f).mp hf
 36354    have hdom := (Lp.memLp f).norm.add h2.norm
 36355    have hw : AEStronglyMeasurable
 36356        (fun x : ℝ => (Real.exp (-c*x) : ℂ) * f x) (volume : Measure ℝ) := by
 36357      have hc : Continuous (fun x : ℝ => (Real.exp (-c*x) : ℂ)) := by fun_prop
 36358      exact hc.aestronglyMeasurable.mul (Lp.aestronglyMeasurable f)
 36359    apply hdom.mono' hw
 36360    exact Eventually.of_forall (fun x => continuous_weight_half_norm_le c x (f x))
 36361  
 36362  /-- Exact equality of partial operators, including their domains. -/
 36363  theorem continuous_modular_square_eq (c : ℝ) :
 36364      continuousModularSquare c = continuousModularOperator (2*c) := by
 36365    apply LinearPMap.eq_of_eq_graph
 36366    ext p
 36367    rcases p with ⟨f,g⟩
 36368    rw [continuous_modular_square_graph_iff]
 36369    constructor
 36370    · rintro ⟨h,hfh,hhg⟩
 36371      apply (continuous_modular_graph_iff (2*c) f g).mpr
 36372      have h1 := (continuous_modular_graph_iff c f h).mp hfh
 36373      have h2 := (continuous_modular_graph_iff c h g).mp hhg
 36374      filter_upwards [h1,h2] with x hx hy
 36375      rw [hy,hx,continuous_weight_double_complex]
 36376      ring
 36377    · intro hfg
 36378      have hf2 := LinearPMap.mem_domain_of_mem_graph hfg
 36379      have hf := continuous_modular_double_domain_le c hf2
 36380      let h := continuousModularOperator c ⟨f,hf⟩
 36381      refine ⟨h,(continuousModularOperator c).mem_graph ⟨f,hf⟩,?_⟩
 36382      apply (continuous_modular_graph_iff c h g).mpr
 36383      have h1 := continuous_modular_apply_ae c ⟨f,hf⟩
 36384      have h2 := (continuous_modular_graph_iff (2*c) f g).mp hfg
 36385      filter_upwards [h1,h2] with x hx hy
 36386      change g x = (Real.exp (-c*x) : ℂ) * (continuousModularOperator c ⟨f,hf⟩) x
 36387      rw [hy,hx,continuous_weight_double_complex]
 36388      ring
 36389  
 36390  theorem continuous_modular_square_domain_eq (c : ℝ) :
 36391      (continuousModularSquare c).domain = (continuousModularOperator (2*c)).domain :=
 36392    congrArg LinearPMap.domain (continuous_modular_square_eq c)
 36393  
 36394  /-- Global composability criterion; no initial domain assumption is added. -/
 36395  theorem continuous_modular_composable_iff (c : ℝ) (f : SpectralHilbert) :
 36396      (∃ hf : f ∈ (continuousModularOperator c).domain,
 36397        continuousModularOperator c ⟨f,hf⟩ ∈ (continuousModularOperator c).domain) ↔
 36398          f ∈ (continuousModularOperator (2*c)).domain := by
 36399    rw [← continuous_modular_square_domain_iff, continuous_modular_square_domain_eq]
 36400  
 36401  theorem continuous_modular_square_closed (c : ℝ) : (continuousModularSquare c).IsClosed := by
 36402    rw [continuous_modular_square_eq]
 36403    exact continuous_modular_closed (2*c)
 36404  
 36405  theorem continuous_modular_square_selfadjoint (c : ℝ) :
 36406      IsSelfAdjoint (continuousModularSquare c) := by
 36407    rw [continuous_modular_square_eq]
 36408    exact continuous_modular_selfadjoint (2*c)
 36409  
 36410  #print axioms partialSquareDomain
 36411  #print axioms continuousModularSquareDomain
 36412  #print axioms continuousModularSquareInput
 36413  #print axioms continuousModularSquare
 36414  #print axioms continuous_modular_square_domain_iff
 36415  #print axioms continuous_modular_square_apply
 36416  #print axioms continuous_modular_square_graph_iff
 36417  #print axioms continuous_weight_double
 36418  #print axioms continuous_weight_double_complex
 36419  #print axioms continuous_weight_half_norm_le
 36420  #print axioms continuous_modular_double_domain_le
 36421  #print axioms continuous_modular_square_eq
 36422  #print axioms continuous_modular_square_domain_eq
 36423  #print axioms continuous_modular_composable_iff
 36424  #print axioms continuous_modular_square_closed
 36425  #print axioms continuous_modular_square_selfadjoint
 36426  
 36427  end
 36428  end ChatgptAudit.Continuous050
 36429  ''',
 36430      "TGLExt/ContinuousModularReconstruction.lean":
 36431  r'''-- ---------------------------------------------------------------------
 36432  -- PEDRA DA BANCADA CHATGPT — ENTREGA_050 (06-07/09/2026), transposta em 07/09/2026
 36433  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 36434  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 36435  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 36436  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 36437  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 36438  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 36439  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 36440  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 36441  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 36442  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 36443  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 36444  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 36445  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 36446  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 36447  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 36448  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 36449  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 36450  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 36451  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 36452  --     da area (9/10 vs 1377/1250 no 2o par).
 36453  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 36454  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 36455  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 36456  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 36457  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 36458  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 36459  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 36460  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 36461  -- ---------------------------------------------------------------------
 36462  import TGLExt.GenericAntilinearAdjoint
 36463  import TGLExt.ContinuousModularSquare
 36464  import TGLExt.ContinuousModularStandardSubspace
 36465  
 36466  set_option autoImplicit false
 36467  set_option maxHeartbeats 1200000
 36468  
 36469  namespace ChatgptAudit.Continuous050
 36470  open ChatgptAudit.Continuous049
 36471  noncomputable section
 36472  
 36473  /-- The generic construction is the already constructed concrete Tomita operator. -/
 36474  theorem continuous_tomita_eq_generic (c : ℝ) (x : (continuousModularOperator c).domain) :
 36475      continuousModularTomita c x =
 36476        genericTomita (continuousModularOperator c) spectralJ x := rfl
 36477  
 36478  def continuousTomitaAdjoint (c : ℝ) : SpectralHilbert →ₛₗ.[starRingEnd ℂ] SpectralHilbert :=
 36479    genericTomitaAdjoint (continuousModularOperator c) spectralJ
 36480  
 36481  theorem continuous_tomita_adjoint_pairing (c : ℝ)
 36482      (x : (continuousModularOperator c).domain) (y : (continuousTomitaAdjoint c).domain) :
 36483      inner ℂ (continuousModularTomita c x) (y : SpectralHilbert) =
 36484        inner ℂ (continuousTomitaAdjoint c y) (x : SpectralHilbert) :=
 36485    generic_adjoint_pairing (continuousModularOperator c) (continuous_modular_selfadjoint c)
 36486      spectralJ spectralJ_involutive x y
 36487  
 36488  theorem continuous_tomita_adjoint_maximal (c : ℝ) {y z : SpectralHilbert}
 36489      (h : ∀ x : (continuousModularOperator c).domain,
 36490        inner ℂ (continuousModularTomita c x) y = inner ℂ z (x : SpectralHilbert)) :
 36491      ∃ hy : y ∈ (continuousTomitaAdjoint c).domain,
 36492        continuousTomitaAdjoint c ⟨y, hy⟩ = z :=
 36493    generic_adjoint_maximal (continuousModularOperator c) (continuous_modular_selfadjoint c)
 36494      spectralJ spectralJ_involutive h
 36495  
 36496  theorem continuous_tomita_adjoint_domain_iff (c : ℝ) (y : SpectralHilbert) :
 36497      y ∈ (continuousTomitaAdjoint c).domain ↔
 36498        ∃ z : SpectralHilbert, ∀ x : (continuousModularOperator c).domain,
 36499          inner ℂ (continuousModularTomita c x) y = inner ℂ z (x : SpectralHilbert) :=
 36500    generic_adjoint_domain_iff (continuousModularOperator c) (continuous_modular_selfadjoint c)
 36501      spectralJ spectralJ_involutive y
 36502  
 36503  theorem continuous_tomita_composition_domain (c : ℝ)
 36504      (x : (continuousModularOperator c).domain) :
 36505      continuousModularTomita c x ∈ (continuousTomitaAdjoint c).domain ↔
 36506        continuousModularOperator c x ∈ (continuousModularOperator c).domain :=
 36507    generic_composition_domain (continuousModularOperator c) spectralJ spectralJ_involutive x
 36508  
 36509  theorem continuous_tomita_adjoint_comp (c : ℝ)
 36510      (x : (continuousModularOperator c).domain)
 36511      (hx : continuousModularOperator c x ∈ (continuousModularOperator c).domain) :
 36512      continuousTomitaAdjoint c
 36513        ⟨continuousModularTomita c x, (continuous_tomita_composition_domain c x).mpr hx⟩ =
 36514          continuousModularOperator c ⟨continuousModularOperator c x, hx⟩ :=
 36515    generic_adjoint_comp (continuousModularOperator c) spectralJ spectralJ_involutive x hx
 36516  
 36517  /-- The full graph characterization below identifies this operator as S†S. -/
 36518  def continuousModularDelta (c : ℝ) : SpectralHilbert →ₗ.[ℂ] SpectralHilbert :=
 36519    continuousModularSquare c
 36520  
 36521  theorem continuous_delta_graph_iff_tomita_comp (c : ℝ) (f g : SpectralHilbert) :
 36522      (f, g) ∈ (continuousModularDelta c).graph ↔
 36523        ∃ hf : f ∈ (continuousModularOperator c).domain,
 36524          ∃ hSf : continuousModularTomita c ⟨f, hf⟩ ∈ (continuousTomitaAdjoint c).domain,
 36525            continuousTomitaAdjoint c ⟨continuousModularTomita c ⟨f, hf⟩, hSf⟩ = g := by
 36526    rw [LinearPMap.mem_graph_iff]
 36527    constructor
 36528    · rintro ⟨x, hx, hy⟩
 36529      dsimp only [Prod.fst, Prod.snd] at hx hy
 36530      subst f
 36531      have hSf := (continuous_tomita_composition_domain c
 36532        ⟨(x : SpectralHilbert), x.property.choose⟩).mpr x.property.choose_spec
 36533      refine ⟨x.property.choose, hSf, ?_⟩
 36534      rw [continuous_tomita_adjoint_comp]
 36535      exact hy
 36536    · rintro ⟨hf, hSf, hg⟩
 36537      have hTf := (continuous_tomita_composition_domain c ⟨f, hf⟩).mp hSf
 36538      let x : (continuousModularDelta c).domain := ⟨f, ⟨hf, hTf⟩⟩
 36539      refine ⟨x, rfl, ?_⟩
 36540      change continuousModularOperator c ⟨continuousModularOperator c ⟨f, hf⟩, hTf⟩ = g
 36541      rw [← continuous_tomita_adjoint_comp c ⟨f, hf⟩ hTf]
 36542      exact hg
 36543  
 36544  theorem continuous_delta_eq_double (c : ℝ) :
 36545      continuousModularDelta c = continuousModularOperator (2*c) :=
 36546    continuous_modular_square_eq c
 36547  
 36548  theorem continuous_delta_domain_iff (c : ℝ) (f : SpectralHilbert) :
 36549      f ∈ (continuousModularDelta c).domain ↔
 36550        ∃ hf : f ∈ (continuousModularOperator c).domain,
 36551          continuousModularTomita c ⟨f, hf⟩ ∈ (continuousTomitaAdjoint c).domain := by
 36552    change (∃ hf : f ∈ (continuousModularOperator c).domain,
 36553      continuousModularOperator c ⟨f, hf⟩ ∈ (continuousModularOperator c).domain) ↔ _
 36554    exact exists_congr (fun hf => (continuous_tomita_composition_domain c ⟨f, hf⟩).symm)
 36555  
 36556  theorem continuous_delta_selfadjoint (c : ℝ) : IsSelfAdjoint (continuousModularDelta c) :=
 36557    continuous_modular_square_selfadjoint c
 36558  
 36559  theorem continuous_delta_closed (c : ℝ) : (continuousModularDelta c).IsClosed :=
 36560    continuous_modular_square_closed c
 36561  
 36562  theorem continuous_delta_energy (c : ℝ) (x : (continuousModularDelta c).domain) :
 36563      (inner ℂ (continuousModularDelta c x) (x : SpectralHilbert)).re =
 36564        ‖continuousModularTomita c ⟨(x : SpectralHilbert), x.property.choose⟩‖ ^ 2 := by
 36565    let u : (continuousModularOperator c).domain := ⟨x, x.property.choose⟩
 36566    have hu : continuousModularOperator c u ∈ (continuousModularOperator c).domain :=
 36567      x.property.choose_spec
 36568    have h := continuous_tomita_adjoint_pairing c u
 36569      ⟨continuousModularTomita c u, (continuous_tomita_composition_domain c u).mpr hu⟩
 36570    rw [continuous_tomita_adjoint_comp c u hu] at h
 36571    change (inner ℂ (continuousModularOperator c
 36572      ⟨continuousModularOperator c u, hu⟩) (u : SpectralHilbert)).re = _
 36573    rw [← h]
 36574    exact (norm_sq_eq_re_inner (𝕜 := ℂ) (continuousModularTomita c u)).symm
 36575  
 36576  theorem continuous_delta_positive (c : ℝ) (x : (continuousModularDelta c).domain) :
 36577      0 ≤ (inner ℂ (x : SpectralHilbert) (continuousModularDelta c x)).re := by
 36578    have h := continuous_delta_energy c x
 36579    rw [← inner_conj_symm (𝕜 := ℂ) (x : SpectralHilbert) (continuousModularDelta c x)]
 36580    change 0 ≤ (inner ℂ (continuousModularDelta c x) (x : SpectralHilbert)).re
 36581    rw [h]
 36582    exact sq_nonneg _
 36583  
 36584  /-- A positive self-adjoint square root, with its exact composition domain proved above. -/
 36585  theorem continuous_modular_positive_square_root (c : ℝ) :
 36586      IsSelfAdjoint (continuousModularOperator c) ∧
 36587        (∀ x : (continuousModularOperator c).domain,
 36588          0 ≤ (inner ℂ (x : SpectralHilbert) (continuousModularOperator c x)).re) ∧
 36589        continuousModularSquare c = continuousModularDelta c :=
 36590    ⟨continuous_modular_selfadjoint c, continuous_modular_positive c, rfl⟩
 36591  
 36592  #print axioms continuous_tomita_eq_generic
 36593  #print axioms continuousTomitaAdjoint
 36594  #print axioms continuous_tomita_adjoint_pairing
 36595  #print axioms continuous_tomita_adjoint_maximal
 36596  #print axioms continuous_tomita_adjoint_domain_iff
 36597  #print axioms continuous_tomita_composition_domain
 36598  #print axioms continuous_tomita_adjoint_comp
 36599  #print axioms continuousModularDelta
 36600  #print axioms continuous_delta_graph_iff_tomita_comp
 36601  #print axioms continuous_delta_eq_double
 36602  #print axioms continuous_delta_domain_iff
 36603  #print axioms continuous_delta_selfadjoint
 36604  #print axioms continuous_delta_closed
 36605  #print axioms continuous_delta_energy
 36606  #print axioms continuous_delta_positive
 36607  #print axioms continuous_modular_positive_square_root
 36608  
 36609  end
 36610  end ChatgptAudit.Continuous050
 36611  ''',
 36612      "TGLExt/ContinuousModularResolvent.lean":
 36613  r'''-- ---------------------------------------------------------------------
 36614  -- PEDRA DA BANCADA CHATGPT — ENTREGA_050 (06-07/09/2026), transposta em 07/09/2026
 36615  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 36616  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 36617  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 36618  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 36619  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 36620  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 36621  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 36622  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 36623  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 36624  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 36625  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 36626  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 36627  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 36628  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 36629  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 36630  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 36631  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 36632  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 36633  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 36634  --     da area (9/10 vs 1377/1250 no 2o par).
 36635  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 36636  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 36637  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 36638  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 36639  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 36640  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 36641  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 36642  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 36643  -- ---------------------------------------------------------------------
 36644  import TGLExt.ContinuousModularSquare
 36645  import Mathlib.Analysis.InnerProductSpace.StarOrder
 36646  import Mathlib.Analysis.CStarAlgebra.ContinuousFunctionalCalculus.Order
 36647  import Mathlib.Analysis.SpecialFunctions.ContinuousFunctionalCalculus.Rpow.Basic
 36648  
 36649  set_option autoImplicit false
 36650  set_option maxHeartbeats 1000000
 36651  
 36652  namespace ChatgptAudit.Continuous050
 36653  open ChatgptAudit.Continuous049 MeasureTheory Filter
 36654  open scoped ENNReal ComplexOrder
 36655  noncomputable section
 36656  
 36657  /-- Use the real action induced by the complex action, avoiding the Lp instance diamond. -/
 36658  local instance instSpectralOperatorRealModule :
 36659      Module ℝ (SpectralHilbert →L[ℂ] SpectralHilbert) :=
 36660    Module.restrictScalars ℝ ℂ (SpectralHilbert →L[ℂ] SpectralHilbert)
 36661  
 36662  /-- The compatible action is pointwise the ordinary real action on the Hilbert space. -/
 36663  theorem spectral_operator_real_smul_apply (r : ℝ)
 36664      (A : SpectralHilbert →L[ℂ] SpectralHilbert) (f : SpectralHilbert) :
 36665      (r • A) f = r • (A f) := by
 36666    change ((r : ℂ) • A) f = r • (A f)
 36667    rw [smul_apply]
 36668    exact algebraMap_smul ℂ r (A f)
 36669  
 36670  /-- Nonnegative scalar weights produce positive bounded operators in the Loewner order. -/
 36671  theorem bounded_spectral_multiplier_nonneg (w : ℝ → ℝ) (hw : Continuous w)
 36672      (hb : ∀ x, ‖w x‖ ≤ 1) (hn : ∀ x, 0 ≤ w x) :
 36673      0 ≤ boundedSpectralMultiplier w hw hb := by
 36674    apply (ContinuousLinearMap.nonneg_iff_isPositive _).mpr
 36675    apply ContinuousLinearMap.isPositive_def'.mpr
 36676    refine ⟨bounded_spectral_multiplier_selfadjoint w hw hb, ?_⟩
 36677    intro f
 36678    change 0 ≤ (inner ℂ (boundedSpectralMultiplier w hw hb f) f).re
 36679    rw [L2.inner_def]
 36680    change 0 ≤ RCLike.re (∫ x : ℝ,
 36681      inner ℂ ((boundedSpectralMultiplier w hw hb f) x) (f x))
 36682    rw [← integral_re (L2.integrable_inner (𝕜 := ℂ) (boundedSpectralMultiplier w hw hb f) f)]
 36683    apply integral_nonneg_of_ae
 36684    filter_upwards [bounded_spectral_multiplier_ae w hw hb f] with x hx
 36685    rw [hx]
 36686    change 0 ≤ (inner ℂ ((w x : ℂ) * f x) (f x)).re
 36687    have he : (inner ℂ ((w x : ℂ) * f x) (f x)).re = w x * ‖f x‖ ^ 2 := by
 36688      simp [RCLike.inner_apply, Complex.mul_re, Complex.normSq_apply, Complex.sq_norm, mul_add]
 36689      ring
 36690    rw [he]
 36691    exact mul_nonneg (hn x) (sq_nonneg _)
 36692  
 36693  theorem spectralA_nonneg (c : ℝ) : 0 ≤ spectralA c :=
 36694    bounded_spectral_multiplier_nonneg _ _ _ (fun x => le_of_lt (spectral_weightA_pos c x))
 36695  
 36696  theorem spectralB_nonneg (c : ℝ) : 0 ≤ spectralB c :=
 36697    bounded_spectral_multiplier_nonneg _ _ _ (fun x => le_of_lt (spectral_weightB_pos c x))
 36698  
 36699  /-- Its resolvent meaning is proved by the two domain identities below. -/
 36700  def continuousResolvent (c : ℝ) : SpectralHilbert →L[ℂ] SpectralHilbert :=
 36701    spectralA c * spectralA c
 36702  
 36703  theorem continuous_resolvent_complement (c : ℝ) :
 36704      1 - continuousResolvent c = spectralB c * spectralB c := by
 36705    have h := spectralAB_square_sum c
 36706    unfold continuousResolvent
 36707    exact sub_eq_iff_eq_add.mpr (by simpa only [add_comm] using h.symm)
 36708  
 36709  theorem continuous_resolvent_sqrt (c : ℝ) :
 36710      CFC.sqrt (continuousResolvent c) = spectralA c :=
 36711    CFC.sqrt_unique rfl (spectralA_nonneg c)
 36712  
 36713  theorem continuous_resolvent_complement_sqrt (c : ℝ) :
 36714      CFC.sqrt (1 - continuousResolvent c) = spectralB c :=
 36715    CFC.sqrt_unique (continuous_resolvent_complement c).symm (spectralB_nonneg c)
 36716  
 36717  /-- The graph coordinates are genuine bounded CFC roots. -/
 36718  theorem continuous_modular_graph_from_cfc (c : ℝ) (f g : SpectralHilbert) :
 36719      (f,g) ∈ (continuousModularOperator c).graph ↔
 36720        ∃ h : SpectralHilbert,
 36721          CFC.sqrt (continuousResolvent c) h = f ∧
 36722          CFC.sqrt (1 - continuousResolvent c) h = g := by
 36723    rw [continuous_resolvent_sqrt, continuous_resolvent_complement_sqrt]
 36724    exact bounded_graph_param_iff (spectralA c) (spectralB c) (spectralA_injective c) f g
 36725  
 36726  theorem continuous_modular_domain_from_cfc (c : ℝ) :
 36727      (continuousModularOperator c).domain =
 36728        (CFC.sqrt (continuousResolvent c)).range := by
 36729    rw [continuous_resolvent_sqrt]
 36730    rfl
 36731  
 36732  
 36733  /-- Pointwise meaning of the bounded resolvent, independent of its inverse identities. -/
 36734  theorem continuous_resolvent_ae (c : ℝ) (f : SpectralHilbert) :
 36735      continuousResolvent c f =ᵐ[volume]
 36736        fun x => (spectralWeightA c x : ℂ)^2 * f x := by
 36737    filter_upwards [spectralA_ae c (spectralA c f), spectralA_ae c f] with x haa ha
 36738    change (spectralA c (spectralA c f)) x = _
 36739    rw [haa,ha]
 36740    ring
 36741  
 36742  /-- The two bounded coordinates construct both successive domain witnesses. -/
 36743  theorem continuous_resolvent_square_graph (c : ℝ) (f : SpectralHilbert) :
 36744      (continuousResolvent c f, spectralB c (spectralB c f)) ∈
 36745        (continuousModularSquare c).graph := by
 36746    rw [continuous_modular_square_graph_iff]
 36747    refine ⟨spectralA c (spectralB c f), ?_, ?_⟩
 36748    · apply (bounded_graph_param_iff (spectralA c) (spectralB c)
 36749        (spectralA_injective c) _ _).mpr
 36750      refine ⟨spectralA c f,rfl,?_⟩
 36751      exact congrArg (fun F : SpectralHilbert →L[ℂ] SpectralHilbert => F f)
 36752        (spectralAB_commute c).symm
 36753    · apply (bounded_graph_param_iff (spectralA c) (spectralB c)
 36754        (spectralA_injective c) _ _).mpr
 36755      exact ⟨spectralB c f,rfl,rfl⟩
 36756  
 36757  theorem continuous_resolvent_mem_square_domain (c : ℝ) (f : SpectralHilbert) :
 36758      continuousResolvent c f ∈ (continuousModularSquare c).domain :=
 36759    LinearPMap.mem_domain_of_mem_graph (continuous_resolvent_square_graph c f)
 36760  
 36761  theorem continuous_resolvent_square_apply (c : ℝ) (f : SpectralHilbert) :
 36762      continuousModularSquare c
 36763        ⟨continuousResolvent c f, continuous_resolvent_mem_square_domain c f⟩ =
 36764          spectralB c (spectralB c f) :=
 36765    ((LinearPMap.image_iff (continuous_resolvent_mem_square_domain c f)).mpr
 36766      (continuous_resolvent_square_graph c f)).symm
 36767  
 36768  /-- (I+T_c²) C_c f=f, with C_c f proved to lie in the full square domain. -/
 36769  theorem continuous_resolvent_right_inverse (c : ℝ) (f : SpectralHilbert) :
 36770      continuousResolvent c f +
 36771        continuousModularSquare c
 36772          ⟨continuousResolvent c f, continuous_resolvent_mem_square_domain c f⟩ = f := by
 36773    rw [continuous_resolvent_square_apply]
 36774    exact congrArg (fun F : SpectralHilbert →L[ℂ] SpectralHilbert => F f)
 36775      (spectralAB_square_sum c)
 36776  
 36777  /-- C_c (x+T_c²x)=x for every x in the actual composition domain. -/
 36778  theorem continuous_resolvent_left_inverse (c : ℝ)
 36779      (x : (continuousModularSquare c).domain) :
 36780      continuousResolvent c ((x : SpectralHilbert) + continuousModularSquare c x) =
 36781        (x : SpectralHilbert) := by
 36782    apply Lp.ext
 36783    have hg : ((x : SpectralHilbert), continuousModularSquare c x) ∈
 36784        (continuousModularOperator (2*c)).graph := by
 36785      rw [← continuous_modular_square_eq]
 36786      exact (continuousModularSquare c).mem_graph x
 36787    have hq := (continuous_modular_graph_iff (2*c) _ _).mp hg
 36788    filter_upwards [
 36789        continuous_resolvent_ae c ((x : SpectralHilbert) + continuousModularSquare c x),
 36790        Lp.coeFn_add (x : SpectralHilbert) (continuousModularSquare c x), hq]
 36791      with ξ hC hadd hQ
 36792    rw [hC,hadd,Pi.add_apply,hQ,continuous_weight_double_complex]
 36793    have hs : (spectralWeightA c ξ : ℂ)^2 + (spectralWeightB c ξ : ℂ)^2 = 1 := by
 36794      exact_mod_cast spectral_weight_square_sum c ξ
 36795    have hr : (spectralWeightB c ξ : ℂ) =
 36796        (Real.exp (-c*ξ) : ℂ) * (spectralWeightA c ξ : ℂ) := by
 36797      exact_mod_cast spectral_weight_ratio c ξ
 36798    calc
 36799      _ = ((spectralWeightA c ξ : ℂ)^2 +
 36800          ((Real.exp (-c*ξ) : ℂ) * (spectralWeightA c ξ : ℂ))^2) *
 36801            (x : SpectralHilbert) ξ := by ring
 36802      _ = (x : SpectralHilbert) ξ := by rw [← hr,hs,one_mul]
 36803  
 36804  /-- Uniqueness of the bounded resolvent among maps satisfying the right-inverse domain law. -/
 36805  theorem continuous_resolvent_unique (c : ℝ)
 36806      (R : SpectralHilbert →L[ℂ] SpectralHilbert)
 36807      (hdom : ∀ f : SpectralHilbert, R f ∈ (continuousModularSquare c).domain)
 36808      (hinv : ∀ f : SpectralHilbert,
 36809        R f + continuousModularSquare c ⟨R f,hdom f⟩ = f) :
 36810      R = continuousResolvent c := by
 36811    apply ContinuousLinearMap.ext
 36812    intro f
 36813    have h := continuous_resolvent_left_inverse c ⟨R f,hdom f⟩
 36814    rw [hinv f] at h
 36815    exact h.symm
 36816  
 36817  #print axioms instSpectralOperatorRealModule
 36818  #print axioms spectral_operator_real_smul_apply
 36819  #print axioms bounded_spectral_multiplier_nonneg
 36820  #print axioms spectralA_nonneg
 36821  #print axioms spectralB_nonneg
 36822  #print axioms continuousResolvent
 36823  #print axioms continuous_resolvent_complement
 36824  #print axioms continuous_resolvent_sqrt
 36825  #print axioms continuous_resolvent_complement_sqrt
 36826  #print axioms continuous_modular_graph_from_cfc
 36827  #print axioms continuous_modular_domain_from_cfc
 36828  
 36829  #print axioms continuous_resolvent_ae
 36830  #print axioms continuous_resolvent_square_graph
 36831  #print axioms continuous_resolvent_mem_square_domain
 36832  #print axioms continuous_resolvent_square_apply
 36833  #print axioms continuous_resolvent_right_inverse
 36834  #print axioms continuous_resolvent_left_inverse
 36835  #print axioms continuous_resolvent_unique
 36836  
 36837  end
 36838  end ChatgptAudit.Continuous050
 36839  ''',
 36840      "TGLExt/OpticalVolterraBalance.lean":
 36841  r'''-- ---------------------------------------------------------------------
 36842  -- PEDRA DA BANCADA CHATGPT — ENTREGA_051 (06-07/09/2026), transposta em 07/09/2026
 36843  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 36844  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 36845  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 36846  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 36847  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 36848  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 36849  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 36850  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 36851  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 36852  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 36853  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 36854  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 36855  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 36856  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 36857  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 36858  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 36859  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 36860  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 36861  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 36862  --     da area (9/10 vs 1377/1250 no 2o par).
 36863  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 36864  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 36865  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 36866  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 36867  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 36868  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 36869  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 36870  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 36871  -- ---------------------------------------------------------------------
 36872  import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
 36873  import Mathlib.Analysis.Convex.Basic
 36874  import Mathlib.Analysis.Calculus.Deriv.Mul
 36875  import Mathlib.Tactic
 36876  
 36877  set_option autoImplicit false
 36878  
 36879  namespace ChatgptAudit.Optical051
 36880  open MeasureTheory Set
 36881  noncomputable section
 36882  
 36883  /-- The oriented primitive with base point zero. -/
 36884  def opticalPrimitive (f : ℝ → ℝ) (t : ℝ) : ℝ :=
 36885    ∫ s in 0..t, f s
 36886  
 36887  /-- The optical correction, defined independently of heat and entropy. -/
 36888  def opticalVolterraCorrection (A F : ℝ → ℝ) (t : ℝ) : ℝ :=
 36889    ∫ s in 0..t, A s * opticalPrimitive F s
 36890  
 36891  /-- Ricci variation remaining even when matter agrees pointwise with Ricci. -/
 36892  def opticalCurvatureDrift (R : ℝ → ℝ) (t : ℝ) : ℝ :=
 36893    opticalPrimitive R t - t * R t
 36894  
 36895  theorem optical_primitive_zero (f : ℝ → ℝ) : opticalPrimitive f 0 = 0 := by
 36896    simp [opticalPrimitive]
 36897  
 36898  theorem optical_primitive_const (r t : ℝ) :
 36899      opticalPrimitive (fun _ => r) t = t * r := by
 36900    simp [opticalPrimitive]
 36901  
 36902  theorem optical_primitive_intervalIntegrable (I : Set ℝ) (hI : Convex ℝ I)
 36903      (h0 : 0 ∈ I) (f : ℝ → ℝ) (hf : ContinuousOn f I) (t : ℝ) (ht : t ∈ I) :
 36904      IntervalIntegrable f volume 0 t :=
 36905    (hf.mono (hI.ordConnected.uIcc_subset h0 ht)).intervalIntegrable
 36906  
 36907  theorem optical_primitive_hasDerivAt (I : Set ℝ) (ho : IsOpen I) (hI : Convex ℝ I)
 36908      (h0 : 0 ∈ I) (f : ℝ → ℝ) (hf : ContinuousOn f I) (t : ℝ) (ht : t ∈ I) :
 36909      HasDerivAt (opticalPrimitive f) (f t) t := by
 36910    exact intervalIntegral.integral_hasDerivAt_right
 36911      (optical_primitive_intervalIntegrable I hI h0 f hf t ht)
 36912      (ContinuousOn.stronglyMeasurableAtFilter ho hf t ht)
 36913      ((hf t ht).continuousAt (ho.mem_nhds ht))
 36914  
 36915  theorem optical_primitive_continuousOn (I : Set ℝ) (ho : IsOpen I) (hI : Convex ℝ I)
 36916      (h0 : 0 ∈ I) (f : ℝ → ℝ) (hf : ContinuousOn f I) :
 36917      ContinuousOn (opticalPrimitive f) I := by
 36918    intro t ht
 36919    exact (optical_primitive_hasDerivAt I ho hI h0 f hf t ht).continuousAt.continuousWithinAt
 36920  
 36921  /-- Integrating Raychaudhuri with zero initial expansion, in either time direction. -/
 36922  theorem optical_expansion_integral (I : Set ℝ) (hI : Convex ℝ I) (h0 : 0 ∈ I)
 36923      (theta R F : ℝ → ℝ) (hR : ContinuousOn R I) (hF : ContinuousOn F I)
 36924      (htheta : ∀ s ∈ I, HasDerivAt theta (-R s - F s) s)
 36925      (htheta0 : theta 0 = 0) (t : ℝ) (ht : t ∈ I) :
 36926      theta t = -opticalPrimitive R t - opticalPrimitive F t := by
 36927    have hRi := optical_primitive_intervalIntegrable I hI h0 R hR t ht
 36928    have hFi := optical_primitive_intervalIntegrable I hI h0 F hF t ht
 36929    have hFTC := intervalIntegral.integral_eq_sub_of_hasDerivAt
 36930      (fun s hs => htheta s (hI.ordConnected.uIcc_subset h0 ht hs)) (hRi.neg.sub hFi)
 36931    calc
 36932      theta t = ∫ s in 0..t, -R s - F s := by
 36933        simpa only [htheta0, sub_zero] using hFTC.symm
 36934      _ = -opticalPrimitive R t - opticalPrimitive F t := by
 36935        rw [intervalIntegral.integral_sub (f := fun s => -R s) (g := F) hRi.neg hFi,
 36936          intervalIntegral.integral_neg]
 36937        rfl
 36938  
 36939  /-- The exact finite balance, including variable Ricci and matter data. -/
 36940  theorem optical_volterra_balance (I : Set ℝ) (ho : IsOpen I) (hI : Convex ℝ I)
 36941      (h0 : 0 ∈ I) (A theta R F M Q : ℝ → ℝ) (K : ℝ)
 36942      (hR : ContinuousOn R I) (hF : ContinuousOn F I) (hM : ContinuousOn M I)
 36943      (hA : ∀ s ∈ I, HasDerivAt A (A s * theta s) s)
 36944      (htheta : ∀ s ∈ I, HasDerivAt theta (-R s - F s) s)
 36945      (htheta0 : theta 0 = 0)
 36946      (hQ : ∀ s ∈ I, HasDerivAt Q (-K * s * M s * A s) s)
 36947      (hQ0 : Q 0 = 0) (t : ℝ) (ht : t ∈ I) :
 36948      Q t - K * (A t - A 0) =
 36949        K * ∫ s in 0..t, A s *
 36950          (opticalPrimitive F s + opticalPrimitive R s - s * M s) := by
 36951    have hAc : ContinuousOn A I := fun s hs =>
 36952      (hA s hs).continuousAt.continuousWithinAt
 36953    have hRc := optical_primitive_continuousOn I ho hI h0 R hR
 36954    have hFc := optical_primitive_continuousOn I ho hI h0 F hF
 36955    have hgc : ContinuousOn
 36956        (fun s => K * (A s * (opticalPrimitive F s + opticalPrimitive R s - s * M s))) I :=
 36957      continuousOn_const.mul (hAc.mul ((hFc.add hRc).sub (continuousOn_id.mul hM)))
 36958    have hd : ∀ s ∈ uIcc 0 t,
 36959        HasDerivAt (fun u => Q u - K * (A u - A 0))
 36960          (K * (A s * (opticalPrimitive F s + opticalPrimitive R s - s * M s))) s := by
 36961      intro s hs
 36962      have hsI := hI.ordConnected.uIcc_subset h0 ht hs
 36963      have he := (hQ s hsI).sub (((hA s hsI).sub_const (A 0)).const_mul K)
 36964      convert he using 1
 36965      all_goals first
 36966        | rfl
 36967        | (rw [optical_expansion_integral I hI h0 theta R F hR hF htheta htheta0 s hsI]; ring)
 36968    have hFTC := intervalIntegral.integral_eq_sub_of_hasDerivAt hd
 36969      ((hgc.mono (hI.ordConnected.uIcc_subset h0 ht)).intervalIntegrable)
 36970    rw [intervalIntegral.integral_const_mul] at hFTC
 36971    simpa only [hQ0, sub_self, mul_zero, sub_zero] using hFTC.symm
 36972  
````
