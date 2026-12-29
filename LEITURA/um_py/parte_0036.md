<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 36 de 484 · reading edition, part 36 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 43.869 a 45.198 do um.py; bytes [2567685, 2638367) da fonte (o original exato desta faixa: `curl -L -r 2567685-2638366 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0035.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0037.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0036.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 43869  /-- [KERNEL] ★★★ **O LEVANTAMENTO DISPARA na torre PERIODICA**: para todo perfil com
 43870      periodo comum `T` das fases locais e todo horizonte omega-invariante `h`, a esperanca
 43871      de Takesaki CONSTRUIDA (`periodicExpectationInput`) e covariante sobre o fator:
 43872      `Ad(h) ∘ E = E ∘ Ad(h)`. Antes desta pedra o antecedente `I : ExpectationInput P` de
 43873      `the_lift_on_the_tower` era hipotese; agora e termo. -/
 43874  theorem the_lift_fires_on_the_periodic_tower (T : ℝ) (hT : 0 < T)
 43875      (hp : LocalPhasePeriod P T) (h : TowerHorizon P) :
 43876      ∀ A ∈ theFactorObject P,
 43877        adT h ((periodicExpectationInput P T hT hp).E A)
 43878          = (periodicExpectationInput P T hT hp).E (adT h A) :=
 43879    the_lift_on_the_tower (periodicExpectationInput P T hT hp) h
 43880  
 43881  /-- [KERNEL] ★★ o caso ESTACIONARIO nao tracial (`w(n) = p`, `p ≠ 1/2`): o periodo e
 43882      `2π/|log p − log(1−p)|` (o invariante T do fator de Powers, agora sem importacao). -/
 43883  theorem the_lift_fires_on_the_stationary_tower (p : ℝ) (hp : ∀ n, P.w n = p)
 43884      (hne : p ≠ 1/2) (h : TowerHorizon P) :
 43885      ∀ A ∈ theFactorObject P,
 43886        adT h ((stationaryExpectationInput P p hp hne).E A)
 43887          = (stationaryExpectationInput P p hp hne).E (adT h A) :=
 43888    the_lift_on_the_tower (stationaryExpectationInput P p hp hne) h
 43889  
 43890  /-- [KERNEL] ★ o caso TRACIAL (`w = 1/2`): `E = id`, a covariancia e imediata — registrada
 43891      para que os TRES habitantes construidos estejam sob o mesmo enunciado. -/
 43892  theorem the_lift_fires_on_the_tracial_tower (hp : ∀ n, P.w n = 1/2) (h : TowerHorizon P) :
 43893      ∀ A ∈ theFactorObject P,
 43894        adT h ((tracialExpectationInput P hp).E A)
 43895          = (tracialExpectationInput P hp).E (adT h A) :=
 43896    the_lift_on_the_tower (tracialExpectationInput P hp) h
 43897  
 43898  /-- [KERNEL] ★★ **unicidade + covariancia**: QUALQUER habitante do contrato coincide com o
 43899      periodico sobre M (`the_expectation_is_unique`) e, portanto, e covariante por todo
 43900      horizonte — nao ha esperanca «alternativa» que escape ao levantamento. -/
 43901  theorem every_expectation_on_the_periodic_tower_is_covariant (T : ℝ) (hT : 0 < T)
 43902      (hp : LocalPhasePeriod P T) (I : ExpectationInput P) (h : TowerHorizon P) :
 43903      ∀ A ∈ theFactorObject P,
 43904        I.E A = (periodicExpectationInput P T hT hp).E A ∧
 43905          adT h (I.E A) = I.E (adT h A) :=
 43906    fun A hA => ⟨the_expectation_is_unique I (periodicExpectationInput P T hT hp) A hA,
 43907      the_lift_on_the_tower I h A hA⟩
 43908  
 43909  /-- [KERNEL] ★ o que NAO se prova aqui, dito como enunciado condicional: para um perfil
 43910      SEM periodo comum o antecedente segue hipotese — a implicacao permanece a mesma. -/
 43911  theorem the_lift_on_the_aperiodic_tower_is_still_conditional (I : ExpectationInput P)
 43912      (h : TowerHorizon P) :
 43913      ∀ A ∈ theFactorObject P, adT h (I.E A) = I.E (adT h A) :=
 43914    the_lift_on_the_tower I h
 43915  
 43916  /-- [KERNEL] ★★ **o funcional de resposta transporta covariante na torre** (a forma do G_μν global
 43917      condicional, agora com a esperanca CONSTRUIDA): se a fonte `K` preserva M e transporta covariante
 43918      por `h`, entao `E ∘ K` transporta covariante — o corolario `response_covariant` da face finita
 43919      (v143) sobe a torre para todo horizonte omega-invariante e todo perfil periodico. -/
 43920  theorem response_covariant_on_the_periodic_tower (T : ℝ) (hT : 0 < T)
 43921      (hp : LocalPhasePeriod P T) (h : TowerHorizon P)
 43922      (K : (TowerHilbert P →L[ℂ] TowerHilbert P) → (TowerHilbert P →L[ℂ] TowerHilbert P))
 43923      (hKmem : ∀ A ∈ theFactorObject P, K A ∈ theFactorObject P)
 43924      (hKcov : ∀ A ∈ theFactorObject P, adT h (K A) = K (adT h A)) :
 43925      ∀ A ∈ theFactorObject P,
 43926        adT h ((periodicExpectationInput P T hT hp).E (K A))
 43927          = (periodicExpectationInput P T hT hp).E (K (adT h A)) := by
 43928    intro A hA
 43929    rw [the_lift_on_the_tower (periodicExpectationInput P T hT hp) h (K A) (hKmem A hA), hKcov A hA]
 43930  
 43931  #print axioms response_covariant_on_the_periodic_tower
 43932  #print axioms the_lift_fires_on_the_periodic_tower
 43933  #print axioms the_lift_fires_on_the_stationary_tower
 43934  #print axioms the_lift_fires_on_the_tracial_tower
 43935  #print axioms every_expectation_on_the_periodic_tower_is_covariant
 43936  #print axioms the_lift_on_the_aperiodic_tower_is_still_conditional
 43937  end
 43938  end TGLExt
 43939  ''',
 43940      "TGLExt/TheModularFlowIsAHorizon.lean":
 43941  r'''-- ---------------------------------------------------------------------
 43942  -- PEDRA DA GERENCIA (Claude, sessao d554e796) — 06/09/2026 — v329
 43943  -- O FLUXO MODULAR E UM HORIZONTE: o primeiro habitante NAO TRIVIAL de `TowerHorizon P`.
 43944  -- `Delta^{it}` (o `modularFlowUnitary` da v311) e unitario, normaliza o fator
 43945  -- (`modularConjugation_preserves_factor`) e preserva omega
 43946  -- (`modularConjugation_preserves_state`): logo e um `TowerHorizon`, e o levantamento
 43947  -- (`the_lift_on_the_tower`) da, para o habitante periodico da esperanca, a
 43948  -- COVARIANCIA MODULAR da esperanca: E(sigma_t A) = sigma_t(E A). Composicao de
 43949  -- teoremas do kernel; nenhum axioma novo. NAO move gate; nao e fisica.
 43950  -- ---------------------------------------------------------------------
 43951  import TGLExt.ModularPower
 43952  import TGLExt.TheOathOnTheTower
 43953  import TGLExt.PeriodicCentralizerExpectation
 43954  
 43955  set_option autoImplicit false
 43956  set_option maxHeartbeats 400000
 43957  namespace TGLExt
 43958  open ChatgptAudit
 43959  noncomputable section
 43960  variable {P : SiteProfile}
 43961  
 43962  /-- o unitario `Delta^{it}` como operador limitado. -/
 43963  def modularFlowCLM (P : SiteProfile) (t : ℝ) : TowerHilbert P →L[ℂ] TowerHilbert P :=
 43964    ((modularFlowUnitary P t).toContinuousLinearEquiv : TowerHilbert P →L[ℂ] TowerHilbert P)
 43965  
 43966  theorem modularFlowCLM_apply (t : ℝ) (x : TowerHilbert P) :
 43967      modularFlowCLM P t x = modularFlow P t x := rfl
 43968  
 43969  theorem modularFlowCLM_mul (s t : ℝ) :
 43970      modularFlowCLM P s * modularFlowCLM P t = modularFlowCLM P (s + t) := by
 43971    ext x
 43972    change modularFlow P s (modularFlow P t x) = modularFlow P (s + t) x
 43973    exact modularFlow_group s t x
 43974  
 43975  theorem modularFlowCLM_zero : modularFlowCLM P 0 = 1 := by
 43976    ext x
 43977    exact modularFlow_zero_time x
 43978  
 43979  /-- o adjunto de `Delta^{it}` e `Delta^{-it}` (isometria sobrejetiva). -/
 43980  theorem modularFlowCLM_star (t : ℝ) : star (modularFlowCLM P t) = modularFlowCLM P (-t) := by
 43981    rw [ContinuousLinearMap.star_eq_adjoint]
 43982    apply ContinuousLinearMap.ext
 43983    intro y
 43984    apply ext_inner_left ℂ
 43985    intro x
 43986    rw [ContinuousLinearMap.adjoint_inner_right]
 43987    change inner ℂ (modularFlow P t x) y = inner ℂ x (modularFlow P (-t) y)
 43988    have h := (modularFlowIsometry P t).inner_map_map x (modularFlow P (-t) y)
 43989    change inner ℂ (modularFlow P t x) (modularFlow P t (modularFlow P (-t) y)) = inner ℂ x (modularFlow P (-t) y) at h
 43990    rw [modularFlow_group, add_neg_cancel, modularFlow_zero_time] at h
 43991    exact h
 43992  
 43993  theorem modularConjugation_eq_sandwich (t : ℝ) (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 43994      modularConjugation P t A = modularFlowCLM P t * A * star (modularFlowCLM P t) := by
 43995    rw [modularFlowCLM_star]
 43996    ext x
 43997    rfl
 43998  
 43999  /-- ★★★ [KERNEL] **o fluxo modular E um horizonte da torre** — unitario, normaliza M, preserva omega. -/
 44000  def modularHorizon (P : SiteProfile) (t : ℝ) : TowerHorizon P where
 44001    U := modularFlowCLM P t
 44002    unitary_left := by rw [modularFlowCLM_star, modularFlowCLM_mul, neg_add_cancel, modularFlowCLM_zero]
 44003    unitary_right := by rw [modularFlowCLM_star, modularFlowCLM_mul, add_neg_cancel, modularFlowCLM_zero]
 44004    normalizes := by
 44005      intro A hA
 44006      rw [← modularConjugation_eq_sandwich]
 44007      exact (modularConjugation_preserves_factor P t A).mp hA
 44008    normalizes_inv := by
 44009      intro A hA
 44010      have hst : modularFlowCLM P t = star (modularFlowCLM P (-t)) := by
 44011        rw [modularFlowCLM_star, neg_neg]
 44012      rw [modularFlowCLM_star, hst, ← modularConjugation_eq_sandwich]
 44013      exact (modularConjugation_preserves_factor P (-t) A).mp hA
 44014    preserves := by
 44015      intro A _
 44016      rw [← modularConjugation_eq_sandwich]
 44017      exact modularConjugation_preserves_state t A
 44018  
 44019  theorem adT_modularHorizon (t : ℝ) (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 44020      adT (modularHorizon P t) A = modularConjugation P t A :=
 44021    (modularConjugation_eq_sandwich t A).symm
 44022  
 44023  /-- ★★★★ [KERNEL] **a esperanca de Takesaki construida COMUTA com o fluxo modular** (perfil periodico):
 44024      `E (sigma_t A) = sigma_t (E A)` para todo A no fator — o levantamento do Lema 3 disparando num
 44025      horizonte CONCRETO e nao trivial. -/
 44026  theorem periodic_expectation_commutes_with_modular_flow (T : ℝ) (hT : 0 < T)
 44027      (hp : LocalPhasePeriod P T) (t : ℝ) :
 44028      ∀ A ∈ theFactorObject P,
 44029        modularConjugation P t ((periodicExpectationInput P T hT hp).E A)
 44030          = (periodicExpectationInput P T hT hp).E (modularConjugation P t A) := by
 44031    intro A hA
 44032    have h := the_lift_on_the_tower (periodicExpectationInput P T hT hp) (modularHorizon P t) A hA
 44033    rwa [adT_modularHorizon, adT_modularHorizon] at h
 44034  
 44035  /-- ★★ [KERNEL] o mesmo para QUALQUER habitante do contrato (unicidade): a esperanca de Takesaki,
 44036      seja qual for a sua construcao, comuta com o fluxo modular. -/
 44037  theorem every_expectation_commutes_with_modular_flow (I : ExpectationInput P) (t : ℝ) :
 44038      ∀ A ∈ theFactorObject P,
 44039        modularConjugation P t (I.E A) = I.E (modularConjugation P t A) := by
 44040    intro A hA
 44041    have h := the_lift_on_the_tower I (modularHorizon P t) A hA
 44042    rwa [adT_modularHorizon, adT_modularHorizon] at h
 44043  
 44044  #print axioms modularFlowCLM_star
 44045  #print axioms modularConjugation_eq_sandwich
 44046  #print axioms modularHorizon
 44047  #print axioms adT_modularHorizon
 44048  #print axioms periodic_expectation_commutes_with_modular_flow
 44049  #print axioms every_expectation_commutes_with_modular_flow
 44050  end
 44051  end TGLExt
 44052  ''',
 44053      # ===== v328: ENTREGAS 042..043 DA BANCADA CHATGPT (06/09/2026) — 8 pedras =====
 44054      # 042: completamento conservado da resposta nula — criterio completo (potencial suave); contraexemplo phi = t^2 x
 44055      # exclui toda fonte conservada. 043: tela efetiva de Jacobi (habitante de EquilibriumScreenData so com a,c) e
 44056      # calor construido; balanco quadratico <=> eta(a+c) = 2 pi m; 4a ordem: residuo positivo, igualdade finita falha.
 44057      # [REAL/DERIVED/INPUT/OPEN]: area fisica, retorno estabilizador, materia/geometria, reconstrucao geral OPEN.
 44058      # Auditoria: hashes 100%; 2/2 auditores; recompilacao independente 8/8 trio; guarda; ORDEM_008 cumprida.
 44059      "TGLExt/NullStressCompletion.lean":
 44060  r'''-- ---------------------------------------------------------------------
 44061  -- PEDRA DA BANCADA CHATGPT — ENTREGA_042 (06/09/2026), transposta em 06/09/2026
 44062  -- Lote 042..043 (complementos a ORDEM_009; ORDEM_008 cumprida: zero instancias anonimas, lote compilado
 44063  --   junto em diretorio limpo). 042: COMPLETAMENTO CONSERVADO DA RESPOSTA NULA — criterio completo, na
 44064  --   familia e fundo plano fixados, para a resposta nula admitir fonte conservada: toda fonte suave simetrica
 44065  --   com T(d,d) = c[w(d)]^2 nos nulos e S + f g com S = c(w x w - g^{-1}(w,w) g/2); conservacao <=> df = -c(div w) w;
 44066  --   criterio = existencia de potencial suave; controle phi = t^2/2 admite; CONTRAEXEMPLO phi = t^2 x exclui toda
 44067  --   fonte conservada (inclusive traco variavel) num aberto. 043: TELA EFETIVA DE JACOBI e calor construido —
 44068  --   habitante explicito de EquilibriumScreenData so com (a,c) da metrica (perfis de Riccati; campo nulo,
 44069  --   geodesico, gradiente diag(0,q_a,q_c,0)); opticalScreenHeat = constructedHeat, igual a opticalHeat041 como
 44070  --   germe em t -> 0-; sem casamento: lim D/t^2 = kappa[eta(a+c) - 2 pi m]/(4 pi); com casamento: lim D/t^4 =
 44071  --   kappa eta (a^2+c^2)/(24 pi) > 0 — a igualdade finita exata FALHA, o balanco infinitesimal fica.
 44072  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: familia especificada; L, area fisica, retorno estabilizador,
 44073  --   materia/geometria/normalizacao e reconstrucao geral OPEN.
 44074  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 10/10 + 10/10; 2/2 auditores exit 0;
 44075  --   recompilacao INDEPENDENTE 8/8, axiomas no trio; guarda de colisao; enunciados lidos.
 44076  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito).
 44077  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 44078  -- ---------------------------------------------------------------------
 44079  import TGLExt.ScalarStressConservation
 44080  
 44081  set_option autoImplicit false
 44082  
 44083  namespace ChatgptAudit.Completion042
 44084  open Matrix Filter Topology Set TGLExt ChatgptAudit.Coherent023
 44085  open scoped ContDiff
 44086  noncomputable section
 44087  
 44088  /-- The fixed Minkowski metric, with signature +---. -/
 44089  def flatMetric : TensorField4 := fun _ => eta4
 44090  
 44091  /-- The connection in the same inertial coordinates. -/
 44092  def flatConnection : ConnectionField4 := fun _ _ => 0
 44093  
 44094  /-- The previously constructed scalar stress, on the fixed flat background. -/
 44095  def flatCovectorStress (w : CovectorField4) (coupling : ℝ) : TensorField4 :=
 44096    covectorStressField flatMetric flatMetric w coupling
 44097  
 44098  /-- A variable metric multiple is invisible to every null quadratic reading. -/
 44099  def traceCompletedStress (w : CovectorField4) (coupling : ℝ)
 44100      (f : Coordinate4 → ℝ) : TensorField4 :=
 44101    fun x => flatCovectorStress w coupling x + f x • eta4
 44102  
 44103  /-- The coefficient is extracted from the actual candidate tensor. -/
 44104  def traceCompletion (w : CovectorField4) (coupling : ℝ)
 44105      (T : TensorField4) (x : Coordinate4) : ℝ :=
 44106    (T x - flatCovectorStress w coupling x) 0 0
 44107  
 44108  theorem flat_metric_smooth (U : Set Coordinate4) : SmoothMatrixOn U flatMetric :=
 44109    fun _ _ => contDiffOn_const
 44110  
 44111  theorem flat_metric_inverse (x : Coordinate4) : flatMetric x * flatMetric x = 1 :=
 44112    eta4_mul_self
 44113  
 44114  theorem flat_metric_compatible (x : Coordinate4) :
 44115      ∀ i, covariantTensorJet (flatMetric x) (tensorFieldJet flatMetric x)
 44116        (flatConnection x) i = 0 := by
 44117    intro i
 44118    ext j k
 44119    simp [flatMetric, flatConnection, covariantTensorJet, tensorFieldJet, coordinatePartial]
 44120  
 44121  theorem flat_covector_derivative (w : CovectorField4) (x : Coordinate4)
 44122      (i j : Fin 4) :
 44123      covectorDerivative flatConnection w x i j =
 44124        coordinatePartial (fun y => w y j) x i := by
 44125    simp [covectorDerivative, flatConnection, vectorPartial]
 44126  
 44127  theorem flat_stress_smooth (U : Set Coordinate4) (w : CovectorField4) (coupling : ℝ)
 44128      (hw : SmoothVectorOn U w) : SmoothMatrixOn U (flatCovectorStress w coupling) :=
 44129    covector_stress_field_smooth U flatMetric flatMetric w coupling
 44130      (flat_metric_smooth U) (flat_metric_smooth U) hw
 44131  
 44132  theorem flat_stress_symmetric (w : CovectorField4) (coupling : ℝ) (x : Coordinate4) :
 44133      (flatCovectorStress w coupling x)ᵀ = flatCovectorStress w coupling x :=
 44134    covector_stress_symmetric (flatMetric x) (flatMetric x) (w x) coupling eta4_symm
 44135  
 44136  theorem flat_stress_null (w : CovectorField4) (coupling : ℝ) (x d : Coordinate4)
 44137      (hd : tensorQuad eta4 d = 0) :
 44138      tensorQuad (flatCovectorStress w coupling x) d =
 44139        coupling * (covectorRead (w x) d)^2 :=
 44140    covector_stress_null (flatMetric x) (flatMetric x) (w x) d coupling hd
 44141  
 44142  theorem trace_completed_smooth (U : Set Coordinate4) (w : CovectorField4)
 44143      (coupling : ℝ) (f : Coordinate4 → ℝ) (hw : SmoothVectorOn U w)
 44144      (hf : ContDiffOn ℝ ∞ f U) :
 44145      SmoothMatrixOn U (traceCompletedStress w coupling f) := by
 44146    intro i j
 44147    change ContDiffOn ℝ ∞
 44148      (fun x => flatCovectorStress w coupling x i j + f x * eta4 i j) U
 44149    exact (flat_stress_smooth U w coupling hw i j).add (hf.mul contDiffOn_const)
 44150  
 44151  theorem trace_completed_symmetric (w : CovectorField4) (coupling : ℝ)
 44152      (f : Coordinate4 → ℝ) (x : Coordinate4) :
 44153      (traceCompletedStress w coupling f x)ᵀ = traceCompletedStress w coupling f x := by
 44154    simp only [traceCompletedStress, Matrix.transpose_add, Matrix.transpose_smul,
 44155      flat_stress_symmetric, eta4_symm]
 44156  
 44157  theorem trace_completed_null (w : CovectorField4) (coupling : ℝ)
 44158      (f : Coordinate4 → ℝ) (x d : Coordinate4) (hd : tensorQuad eta4 d = 0) :
 44159      tensorQuad (traceCompletedStress w coupling f x) d =
 44160        coupling * (covectorRead (w x) d)^2 := by
 44161    have he : traceCompletedStress w coupling f x =
 44162        flatCovectorStress w coupling x - (-f x) • eta4 := by
 44163      simp [traceCompletedStress]
 44164    rw [he, tensorQuad_sub_smul, flat_stress_null w coupling x d hd,
 44165      hd, mul_zero, sub_zero]
 44166  
 44167  /-- Algebraic classification; conservation is not assumed for either tensor. -/
 44168  theorem null_stress_classification (w : CovectorField4) (coupling : ℝ)
 44169      (T : TensorField4) (x : Coordinate4) (hs : (T x)ᵀ = T x)
 44170      (hn : ∀ d, tensorQuad eta4 d = 0 →
 44171        tensorQuad (T x) d = coupling * (covectorRead (w x) d)^2) :
 44172      T x = traceCompletedStress w coupling (traceCompletion w coupling T) x := by
 44173    have hsDiff : (T x - flatCovectorStress w coupling x)ᵀ =
 44174        T x - flatCovectorStress w coupling x := by
 44175      rw [Matrix.transpose_sub, hs, flat_stress_symmetric]
 44176    have hnDiff : ∀ d, tensorQuad eta4 d = 0 →
 44177        tensorQuad (T x - flatCovectorStress w coupling x) d = 0 := by
 44178      intro d hd
 44179      have hq := tensorQuad_sub_smul (T x) (flatCovectorStress w coupling x) 1 d
 44180      simp only [one_smul, one_mul] at hq
 44181      rw [hq, hn d hd, flat_stress_null w coupling x d hd, sub_self]
 44182    have he := minkowski_tensor_null_rigidity
 44183      (T x - flatCovectorStress w coupling x) hsDiff hnDiff
 44184    change T x - flatCovectorStress w coupling x =
 44185      traceCompletion w coupling T x • eta4 at he
 44186    change T x = flatCovectorStress w coupling x + traceCompletion w coupling T x • eta4
 44187    rw [← he]
 44188    abel
 44189  
 44190  theorem trace_completion_smooth (U : Set Coordinate4) (w : CovectorField4)
 44191      (coupling : ℝ) (T : TensorField4) (hw : SmoothVectorOn U w)
 44192      (hT : SmoothMatrixOn U T) :
 44193      ContDiffOn ℝ ∞ (traceCompletion w coupling T) U := by
 44194    change ContDiffOn ℝ ∞
 44195      (fun x => T x 0 0 - flatCovectorStress w coupling x 0 0) U
 44196    exact (hT 0 0).sub (flat_stress_smooth U w coupling hw 0 0)
 44197  
 44198  /-- Closedness of w, without imposing the wave equation. -/
 44199  theorem flat_stress_divergence (U : Set Coordinate4) (hU : IsOpen U)
 44200      (w : CovectorField4) (coupling : ℝ) (hw : SmoothVectorOn U w)
 44201      (hclosed : ClosedCovectorOn U w) (x : Coordinate4) (hx : x ∈ U) (j : Fin 4) :
 44202      tensorFieldDivergence flatMetric flatConnection (flatCovectorStress w coupling) x j =
 44203        coupling * (covectorDivergence flatMetric flatConnection w x * w x j) := by
 44204    have hg : ∀ i k, DifferentiableAt ℝ (fun y => flatMetric y i k) x :=
 44205      fun _ _ => differentiableAt_const _
 44206    have hd : ∀ i, tensorFieldJet flatMetric x i =
 44207        -flatConnection x i * flatMetric x - flatMetric x * (flatConnection x i)ᵀ := by
 44208      intro i
 44209      ext k l
 44210      simp [flatMetric, flatConnection, tensorFieldJet, coordinatePartial]
 44211    have hW : ∀ i k, covectorDerivative flatConnection w x i k =
 44212        covectorDerivative flatConnection w x k i := by
 44213      intro i k
 44214      rw [flat_covector_derivative, flat_covector_derivative]
 44215      exact hclosed x hx i k
 44216    exact covector_stress_divergence_closed flatMetric flatMetric flatConnection w coupling x
 44217      hg hg (smooth_vector_differentiableAt U hU w hw x hx)
 44218      (flat_metric_inverse x) eta4_symm (flat_metric_compatible x) hd hW j
 44219  
 44220  /-- The free trace contributes its actual gradient to conservation. -/
 44221  theorem trace_completed_divergence (U : Set Coordinate4) (hU : IsOpen U)
 44222      (w : CovectorField4) (coupling : ℝ) (f : Coordinate4 → ℝ)
 44223      (hw : SmoothVectorOn U w) (hclosed : ClosedCovectorOn U w)
 44224      (hf : ContDiffOn ℝ ∞ f U) (x : Coordinate4) (hx : x ∈ U) (j : Fin 4) :
 44225      tensorFieldDivergence flatMetric flatConnection (traceCompletedStress w coupling f) x j =
 44226        coupling * (covectorDivergence flatMetric flatConnection w x * w x j) +
 44227          coordinatePartial f x j := by
 44228    have hfAt : DifferentiableAt ℝ f x :=
 44229      (hf.differentiableOn (by simp)).differentiableAt (hU.mem_nhds hx)
 44230    have hg : ∀ i k, DifferentiableAt ℝ (fun y => flatMetric y i k) x :=
 44231      fun _ _ => differentiableAt_const _
 44232    have hS : ∀ i k, DifferentiableAt ℝ
 44233        (fun y => flatCovectorStress w coupling y i k) x :=
 44234      smooth_matrix_differentiableAt U hU (flatCovectorStress w coupling)
 44235        (flat_stress_smooth U w coupling hw) x hx
 44236    have hnegTrace : ∀ i k, DifferentiableAt ℝ
 44237        (fun y => ((-f y) • flatMetric y) i k) x := by
 44238      intro i k
 44239      exact hfAt.neg.mul (hg i k)
 44240    have he : traceCompletedStress w coupling f =
 44241        (fun y => flatCovectorStress w coupling y - (-f y) • flatMetric y) := by
 44242      funext y
 44243      simp [traceCompletedStress, flatMetric]
 44244    rw [he, tensorFieldDivergence_sub flatMetric flatConnection
 44245      (flatCovectorStress w coupling) (fun y => (-f y) • flatMetric y) x hS hnegTrace j,
 44246      flat_stress_divergence U hU w coupling hw hclosed x hx j,
 44247      pure_trace_field_divergence flatMetric flatMetric flatConnection (fun y => -f y)
 44248        x hfAt.neg hg (flat_metric_inverse x) (flat_metric_compatible x) j]
 44249    have hneg : coordinatePartial (fun y => -f y) x j = -coordinatePartial f x j := by
 44250      simp [coordinatePartial]
 44251    rw [hneg, sub_neg_eq_add]
 44252  
 44253  #print axioms flatMetric
 44254  #print axioms flatConnection
 44255  #print axioms flatCovectorStress
 44256  #print axioms traceCompletedStress
 44257  #print axioms traceCompletion
 44258  #print axioms flat_metric_smooth
 44259  #print axioms flat_metric_inverse
 44260  #print axioms flat_metric_compatible
 44261  #print axioms flat_covector_derivative
 44262  #print axioms flat_stress_smooth
 44263  #print axioms flat_stress_symmetric
 44264  #print axioms flat_stress_null
 44265  #print axioms trace_completed_smooth
 44266  #print axioms trace_completed_symmetric
 44267  #print axioms trace_completed_null
 44268  #print axioms null_stress_classification
 44269  #print axioms trace_completion_smooth
 44270  #print axioms flat_stress_divergence
 44271  #print axioms trace_completed_divergence
 44272  
 44273  end
 44274  end ChatgptAudit.Completion042
 44275  ''',
 44276      "TGLExt/ConservativeNullResponse.lean":
 44277  r'''-- ---------------------------------------------------------------------
 44278  -- PEDRA DA BANCADA CHATGPT — ENTREGA_042 (06/09/2026), transposta em 06/09/2026
 44279  -- Lote 042..043 (complementos a ORDEM_009; ORDEM_008 cumprida: zero instancias anonimas, lote compilado
 44280  --   junto em diretorio limpo). 042: COMPLETAMENTO CONSERVADO DA RESPOSTA NULA — criterio completo, na
 44281  --   familia e fundo plano fixados, para a resposta nula admitir fonte conservada: toda fonte suave simetrica
 44282  --   com T(d,d) = c[w(d)]^2 nos nulos e S + f g com S = c(w x w - g^{-1}(w,w) g/2); conservacao <=> df = -c(div w) w;
 44283  --   criterio = existencia de potencial suave; controle phi = t^2/2 admite; CONTRAEXEMPLO phi = t^2 x exclui toda
 44284  --   fonte conservada (inclusive traco variavel) num aberto. 043: TELA EFETIVA DE JACOBI e calor construido —
 44285  --   habitante explicito de EquilibriumScreenData so com (a,c) da metrica (perfis de Riccati; campo nulo,
 44286  --   geodesico, gradiente diag(0,q_a,q_c,0)); opticalScreenHeat = constructedHeat, igual a opticalHeat041 como
 44287  --   germe em t -> 0-; sem casamento: lim D/t^2 = kappa[eta(a+c) - 2 pi m]/(4 pi); com casamento: lim D/t^4 =
 44288  --   kappa eta (a^2+c^2)/(24 pi) > 0 — a igualdade finita exata FALHA, o balanco infinitesimal fica.
 44289  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: familia especificada; L, area fisica, retorno estabilizador,
 44290  --   materia/geometria/normalizacao e reconstrucao geral OPEN.
 44291  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 10/10 + 10/10; 2/2 auditores exit 0;
 44292  --   recompilacao INDEPENDENTE 8/8, axiomas no trio; guarda de colisao; enunciados lidos.
 44293  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito).
 44294  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 44295  -- ---------------------------------------------------------------------
 44296  import TGLExt.NullStressCompletion
 44297  
 44298  set_option autoImplicit false
 44299  set_option maxHeartbeats 4000000
 44300  namespace ChatgptAudit.Completion042
 44301  open Matrix Filter Set TGLExt ChatgptAudit ChatgptAudit.Coherent023
 44302  open scoped Topology ContDiff
 44303  noncomputable section
 44304  
 44305  /-- The covector force that a variable metric trace must cancel. -/
 44306  def flatForce (w : CovectorField4) (c : ℝ) : CovectorField4 :=
 44307    fun x j => c*(covectorDivergence flatMetric flatConnection w x*w x j)
 44308  
 44309  theorem coordinate_partial_congr_open (U : Set Coordinate4) (hU : IsOpen U)
 44310      (f g : Coordinate4 → ℝ) (he : Set.EqOn f g U)
 44311      (x : Coordinate4) (hx : x∈U) (i : Fin 4) :
 44312      coordinatePartial f x i=coordinatePartial g x i := by
 44313    have hn : f =ᶠ[𝓝 x] g := by
 44314      filter_upwards [hU.mem_nhds hx] with y hy
 44315      exact he hy
 44316    exact congrArg (fun L : Coordinate4 →L[ℝ] ℝ => L (Pi.single i 1)) hn.fderiv_eq
 44317  
 44318  theorem coordinate_partial_neg_value (f : Coordinate4 → ℝ) (x : Coordinate4)
 44319      (hf : DifferentiableAt ℝ f x) (i : Fin 4) :
 44320      coordinatePartial (fun y => -f y) x i = -coordinatePartial f x i := by
 44321    have h := coordinatePartial_sub (fun _ : Coordinate4 => (0:ℝ)) f x
 44322      (differentiableAt_const 0) hf i
 44323    have hz : coordinatePartial (fun _ : Coordinate4 => (0:ℝ)) x i=0 := by
 44324      simp [coordinatePartial]
 44325    simpa only [zero_sub,hz] using h
 44326  
 44327  /-- Smooth exactness implies closure. No converse on arbitrary domains is asserted. -/
 44328  theorem negative_gradient_force_closed (U : Set Coordinate4) (hU : IsOpen U)
 44329      (force : CovectorField4) (f : Coordinate4 → ℝ)
 44330      (hf : ContDiffOn ℝ ∞ f U)
 44331      (hgrad : ∀ x∈U, ∀ j, coordinatePartial f x j = -force x j) :
 44332      ClosedCovectorOn U force := by
 44333    intro x hx i j
 44334    have he (k : Fin 4) : Set.EqOn (fun y => force y k)
 44335        (fun y => -coordinatePartial f y k) U := by
 44336      intro y hy
 44337      have h := hgrad y hy k
 44338      linarith
 44339    have hd (k : Fin 4) : DifferentiableAt ℝ (fun y => coordinatePartial f y k) x :=
 44340      (((coordinatePartial_smooth U hU f hf k).differentiableOn (by simp)).differentiableAt
 44341        (hU.mem_nhds hx))
 44342    rw [coordinate_partial_congr_open U hU _ _ (he j) x hx i,
 44343      coordinate_partial_congr_open U hU _ _ (he i) x hx j,
 44344      coordinate_partial_neg_value _ x (hd j) i,
 44345      coordinate_partial_neg_value _ x (hd i) j,
 44346      coordinate_partials_commute f x (hf.contDiffAt (hU.mem_nhds hx)) i j]
 44347  
 44348  theorem completed_conserved_iff_gradient (U : Set Coordinate4) (hU : IsOpen U)
 44349      (w : CovectorField4) (c : ℝ) (f : Coordinate4 → ℝ)
 44350      (hw : SmoothVectorOn U w) (hclosed : ClosedCovectorOn U w)
 44351      (hf : ContDiffOn ℝ ∞ f U) :
 44352      (∀ x∈U, ∀ j, tensorFieldDivergence flatMetric flatConnection
 44353        (traceCompletedStress w c f) x j=0) ↔
 44354      (∀ x∈U, ∀ j, coordinatePartial f x j = -flatForce w c x j) := by
 44355    constructor
 44356    · intro h x hx j
 44357      have hd := h x hx j
 44358      rw [trace_completed_divergence U hU w c f hw hclosed hf x hx j] at hd
 44359      dsimp [flatForce]
 44360      linarith
 44361    · intro h x hx j
 44362      rw [trace_completed_divergence U hU w c f hw hclosed hf x hx j,h x hx j]
 44363      simp [flatForce]
 44364  
 44365  theorem conserved_null_response_trace_gradient
 44366      (U : Set Coordinate4) (hU : IsOpen U) (w : CovectorField4) (c : ℝ) (T : TensorField4)
 44367      (hw : SmoothVectorOn U w) (hclosed : ClosedCovectorOn U w)
 44368      (hT : SmoothMatrixOn U T) (hs : ∀ x∈U, (T x)ᵀ=T x)
 44369      (hn : ∀ x∈U, ∀ d, tensorQuad eta4 d=0 →
 44370        tensorQuad (T x) d=c*(covectorRead (w x) d)^2)
 44371      (hdiv : ∀ x∈U, ∀ j, tensorFieldDivergence flatMetric flatConnection T x j=0) :
 44372      ∀ x∈U, ∀ j, coordinatePartial (traceCompletion w c T) x j = -flatForce w c x j := by
 44373    have he : Set.EqOn T (traceCompletedStress w c (traceCompletion w c T)) U := by
 44374      intro x hx
 44375      exact null_stress_classification w c T x (hs x hx) (hn x hx)
 44376    apply (completed_conserved_iff_gradient U hU w c (traceCompletion w c T) hw hclosed
 44377      (trace_completion_smooth U w c T hw hT)).1
 44378    intro x hx j
 44379    rw [← tensorFieldDivergence_congr_on U hU flatMetric flatConnection T
 44380      (traceCompletedStress w c (traceCompletion w c T)) he x hx]
 44381    exact hdiv x hx j
 44382  
 44383  /-- Every symmetric smooth realization, including every variable trace, obeys this obstruction. -/
 44384  theorem conserved_null_response_closed_force
 44385      (U : Set Coordinate4) (hU : IsOpen U) (w : CovectorField4) (c : ℝ) (T : TensorField4)
 44386      (hw : SmoothVectorOn U w) (hclosed : ClosedCovectorOn U w)
 44387      (hT : SmoothMatrixOn U T) (hs : ∀ x∈U, (T x)ᵀ=T x)
 44388      (hn : ∀ x∈U, ∀ d, tensorQuad eta4 d=0 →
 44389        tensorQuad (T x) d=c*(covectorRead (w x) d)^2)
 44390      (hdiv : ∀ x∈U, ∀ j, tensorFieldDivergence flatMetric flatConnection T x j=0) :
 44391      ClosedCovectorOn U (flatForce w c) :=
 44392    negative_gradient_force_closed U hU (flatForce w c) (traceCompletion w c T)
 44393      (trace_completion_smooth U w c T hw hT)
 44394      (conserved_null_response_trace_gradient U hU w c T hw hclosed hT hs hn hdiv)
 44395  
 44396  /-- Smooth realization of all null responses, with covariant conservation on the same open set. -/
 44397  def HasConservedNullRealization (U : Set Coordinate4) (w : CovectorField4) (c : ℝ) : Prop :=
 44398    ∃ T : TensorField4, SmoothMatrixOn U T ∧
 44399      (∀ x∈U, (T x)ᵀ=T x) ∧
 44400      (∀ x∈U, ∀ d, tensorQuad eta4 d=0 → tensorQuad (T x) d=c*(covectorRead (w x) d)^2) ∧
 44401      (∀ x∈U, ∀ j, tensorFieldDivergence flatMetric flatConnection T x j=0)
 44402  
 44403  /-- The exact potential criterion; closure alone is not substituted for global exactness. -/
 44404  theorem conserved_null_realization_iff_potential
 44405      (U : Set Coordinate4) (hU : IsOpen U) (w : CovectorField4) (c : ℝ)
 44406      (hw : SmoothVectorOn U w) (hclosed : ClosedCovectorOn U w) :
 44407      HasConservedNullRealization U w c ↔
 44408        ∃ f : Coordinate4 → ℝ, ContDiffOn ℝ ∞ f U ∧
 44409          ∀ x∈U, ∀ j, coordinatePartial f x j = -flatForce w c x j := by
 44410    constructor
 44411    · rintro ⟨T,hT,hs,hn,hdiv⟩
 44412      exact ⟨traceCompletion w c T,trace_completion_smooth U w c T hw hT,
 44413        conserved_null_response_trace_gradient U hU w c T hw hclosed hT hs hn hdiv⟩
 44414    · rintro ⟨f,hf,hgrad⟩
 44415      refine ⟨traceCompletedStress w c f,trace_completed_smooth U w c f hw hf,
 44416        ?_,?_,(completed_conserved_iff_gradient U hU w c f hw hclosed hf).2 hgrad⟩
 44417      · intro x _
 44418        exact trace_completed_symmetric w c f x
 44419      · intro x _ d hd
 44420        exact trace_completed_null w c f x d hd
 44421  
 44422  theorem nonclosed_force_excludes_realization
 44423      (U : Set Coordinate4) (hU : IsOpen U) (w : CovectorField4) (c : ℝ)
 44424      (hw : SmoothVectorOn U w) (hclosed : ClosedCovectorOn U w)
 44425      (hforce : ¬ ClosedCovectorOn U (flatForce w c)) :
 44426      ¬ HasConservedNullRealization U w c := by
 44427    rintro ⟨T,hT,hs,hn,hdiv⟩
 44428    exact hforce (conserved_null_response_closed_force U hU w c T hw hclosed hT hs hn hdiv)
 44429  
 44430  #print axioms flatForce
 44431  #print axioms coordinate_partial_congr_open
 44432  #print axioms coordinate_partial_neg_value
 44433  #print axioms negative_gradient_force_closed
 44434  #print axioms completed_conserved_iff_gradient
 44435  #print axioms conserved_null_response_trace_gradient
 44436  #print axioms conserved_null_response_closed_force
 44437  #print axioms HasConservedNullRealization
 44438  #print axioms conserved_null_realization_iff_potential
 44439  #print axioms nonclosed_force_excludes_realization
 44440  end
 44441  end ChatgptAudit.Completion042
 44442  ''',
 44443      "TGLExt/NonintegrablePotential.lean":
 44444  r'''-- ---------------------------------------------------------------------
 44445  -- PEDRA DA BANCADA CHATGPT — ENTREGA_042 (06/09/2026), transposta em 06/09/2026
 44446  -- Lote 042..043 (complementos a ORDEM_009; ORDEM_008 cumprida: zero instancias anonimas, lote compilado
 44447  --   junto em diretorio limpo). 042: COMPLETAMENTO CONSERVADO DA RESPOSTA NULA — criterio completo, na
 44448  --   familia e fundo plano fixados, para a resposta nula admitir fonte conservada: toda fonte suave simetrica
 44449  --   com T(d,d) = c[w(d)]^2 nos nulos e S + f g com S = c(w x w - g^{-1}(w,w) g/2); conservacao <=> df = -c(div w) w;
 44450  --   criterio = existencia de potencial suave; controle phi = t^2/2 admite; CONTRAEXEMPLO phi = t^2 x exclui toda
 44451  --   fonte conservada (inclusive traco variavel) num aberto. 043: TELA EFETIVA DE JACOBI e calor construido —
 44452  --   habitante explicito de EquilibriumScreenData so com (a,c) da metrica (perfis de Riccati; campo nulo,
 44453  --   geodesico, gradiente diag(0,q_a,q_c,0)); opticalScreenHeat = constructedHeat, igual a opticalHeat041 como
 44454  --   germe em t -> 0-; sem casamento: lim D/t^2 = kappa[eta(a+c) - 2 pi m]/(4 pi); com casamento: lim D/t^4 =
 44455  --   kappa eta (a^2+c^2)/(24 pi) > 0 — a igualdade finita exata FALHA, o balanco infinitesimal fica.
 44456  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: familia especificada; L, area fisica, retorno estabilizador,
 44457  --   materia/geometria/normalizacao e reconstrucao geral OPEN.
 44458  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 10/10 + 10/10; 2/2 auditores exit 0;
 44459  --   recompilacao INDEPENDENTE 8/8, axiomas no trio; guarda de colisao; enunciados lidos.
 44460  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito).
 44461  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 44462  -- ---------------------------------------------------------------------
 44463  import TGLExt.ConservativeNullResponse
 44464  import TGLExt.CoherentMatterControls
 44465  
 44466  set_option autoImplicit false
 44467  set_option maxHeartbeats 12000000
 44468  set_option maxRecDepth 4096
 44469  
 44470  namespace ChatgptAudit.Completion042
 44471  open Matrix Filter Topology Set TGLExt ChatgptAudit ChatgptAudit.Coherent023
 44472  open scoped ContDiff Matrix.Norms.Elementwise
 44473  noncomputable section
 44474  
 44475  /-- A smooth potential whose induced null response has no conserved completion
 44476  near the specified point in the fixed flat geometry. -/
 44477  def mixedPotential (x : Coordinate4) : ℝ := (x 0)^2*x 1
 44478  
 44479  def mixedCovector (x : Coordinate4) : Coordinate4 := ![2*x 0*x 1,(x 0)^2,0,0]
 44480  
 44481  def mixedPoint : Coordinate4 := ![1,1,0,0]
 44482  
 44483  theorem mixed_potential_smooth : ContDiffOn ℝ ∞ mixedPotential univ := by
 44484    unfold mixedPotential
 44485    fun_prop
 44486  
 44487  theorem mixed_covector_smooth : SmoothVectorOn univ mixedCovector := by
 44488    intro j
 44489    fin_cases j <;> dsimp [mixedCovector] <;> fun_prop
 44490  
 44491  theorem mixed_potential_covector : potentialCovector mixedPotential=mixedCovector := by
 44492    funext x i
 44493    have hf := ((hasFDerivAt_apply (𝕜 := ℝ) 0 x).pow 2).mul
 44494      (hasFDerivAt_apply (𝕜 := ℝ) 1 x)
 44495    change HasFDerivAt (fun y : Coordinate4 => (y 0)^2*y 1) _ x at hf
 44496    change fderiv ℝ (fun y : Coordinate4 => (y 0)^2*y 1) x (Pi.single i 1)=_
 44497    rw [hf.fderiv]
 44498    fin_cases i <;>
 44499      simp [mixedCovector,ContinuousLinearMap.proj_apply,mul_comm,mul_assoc]
 44500  
 44501  theorem mixed_covector_closed : ClosedCovectorOn univ mixedCovector := by
 44502    rw [← mixed_potential_covector]
 44503    exact potential_covector_closed univ isOpen_univ mixedPotential mixed_potential_smooth
 44504  
 44505  theorem mixed_covector_partial (x : Coordinate4) (i j : Fin 4) :
 44506      coordinatePartial (fun y => mixedCovector y j) x i=
 44507        if j=0 then
 44508          2*x 1*(if i=0 then 1 else 0)+2*x 0*(if i=1 then 1 else 0)
 44509        else if j=1 then 2*x 0*(if i=0 then 1 else 0)
 44510        else 0 := by
 44511    fin_cases j
 44512    · have hf := ((hasFDerivAt_apply (𝕜 := ℝ) 0 x).const_mul 2).mul
 44513        (hasFDerivAt_apply (𝕜 := ℝ) 1 x)
 44514      change HasFDerivAt (fun y : Coordinate4 => 2*y 0*y 1) _ x at hf
 44515      change fderiv ℝ (fun y : Coordinate4 => 2*y 0*y 1) x (Pi.single i 1)=_
 44516      rw [hf.fderiv]
 44517      fin_cases i <;>
 44518        simp [ContinuousLinearMap.proj_apply,mul_comm]
 44519    · have hf := (hasFDerivAt_apply (𝕜 := ℝ) 0 x).pow 2
 44520      change fderiv ℝ (fun y : Coordinate4 => (y 0)^2) x (Pi.single i 1)=_
 44521      rw [hf.fderiv]
 44522      fin_cases i <;>
 44523        simp [ContinuousLinearMap.proj_apply]
 44524    · change fderiv ℝ (fun _ : Coordinate4 => (0:ℝ)) x (Pi.single i 1)=_
 44525      norm_num
 44526    · change fderiv ℝ (fun _ : Coordinate4 => (0:ℝ)) x (Pi.single i 1)=_
 44527      norm_num
 44528  
 44529  theorem mixed_covector_divergence (x : Coordinate4) :
 44530      covectorDivergence flatMetric flatConnection mixedCovector x=2*x 1 := by
 44531    unfold covectorDivergence
 44532    simp only [Fin.sum_univ_four]
 44533    norm_num [flatMetric,eta4,flat_covector_derivative,mixed_covector_partial,
 44534      Matrix.diagonal_apply,Matrix.cons_val_two,Matrix.cons_val_three,Fin.isValue]
 44535    have h20 : (2 : Fin 4)≠0 := by decide
 44536    have h21 : (2 : Fin 4)≠1 := by decide
 44537    have h30 : (3 : Fin 4)≠0 := by decide
 44538    have h31 : (3 : Fin 4)≠1 := by decide
 44539    simp only [h20,h21,h30,h31,if_false,add_zero]
 44540  
 44541  theorem mixed_force_formula (c : ℝ) (x : Coordinate4) :
 44542      flatForce mixedCovector c x=![4*c*x 0*(x 1)^2,2*c*(x 0)^2*x 1,0,0] := by
 44543    ext j
 44544    simp only [flatForce,mixed_covector_divergence]
 44545    fin_cases j <;> dsimp [mixedCovector] <;> ring
 44546  
 44547  theorem mixed_force_partial_one_zero (c : ℝ) (x : Coordinate4) :
 44548      coordinatePartial (fun y => flatForce mixedCovector c y 0) x 1=8*c*x 0*x 1 := by
 44549    have he : (fun y => flatForce mixedCovector c y 0)=
 44550        (fun y : Coordinate4 => 4*c*y 0*(y 1)^2) := by
 44551      funext y
 44552      rw [mixed_force_formula]
 44553      rfl
 44554    rw [he]
 44555    have hf := ((hasFDerivAt_apply (𝕜 := ℝ) 0 x).const_mul (4*c)).mul
 44556      ((hasFDerivAt_apply (𝕜 := ℝ) 1 x).pow 2)
 44557    change HasFDerivAt (fun y : Coordinate4 => 4*c*y 0*(y 1)^2) _ x at hf
 44558    unfold coordinatePartial
 44559    rw [hf.fderiv]
 44560    norm_num [ContinuousLinearMap.proj_apply,Pi.single_apply]
 44561    ring
 44562  
 44563  theorem mixed_force_partial_zero_one (c : ℝ) (x : Coordinate4) :
 44564      coordinatePartial (fun y => flatForce mixedCovector c y 1) x 0=4*c*x 0*x 1 := by
 44565    have he : (fun y => flatForce mixedCovector c y 1)=
 44566        (fun y : Coordinate4 => 2*c*(y 0)^2*y 1) := by
 44567      funext y
 44568      rw [mixed_force_formula]
 44569      rfl
 44570    rw [he]
 44571    have hf := (((hasFDerivAt_apply (𝕜 := ℝ) 0 x).pow 2).const_mul (2*c)).mul
 44572      (hasFDerivAt_apply (𝕜 := ℝ) 1 x)
 44573    change HasFDerivAt (fun y : Coordinate4 => 2*c*(y 0)^2*y 1) _ x at hf
 44574    unfold coordinatePartial
 44575    rw [hf.fderiv]
 44576    norm_num [ContinuousLinearMap.proj_apply,Pi.single_apply]
 44577    ring
 44578  
 44579  /-- This is the (1,0) antisymmetric partial difference. The (0,1)
 44580  component has the opposite sign and the same nonvanishing obstruction. -/
 44581  theorem mixed_force_curl (c : ℝ) (x : Coordinate4) :
 44582      coordinatePartial (fun y => flatForce mixedCovector c y 0) x 1-
 44583        coordinatePartial (fun y => flatForce mixedCovector c y 1) x 0=
 44584          4*c*x 0*x 1 := by
 44585    rw [mixed_force_partial_one_zero,mixed_force_partial_zero_one]
 44586    ring
 44587  
 44588  theorem mixed_force_not_closed (U : Set Coordinate4) (hpoint : mixedPoint∈U)
 44589      (c : ℝ) (hc : c≠0) : ¬ClosedCovectorOn U (flatForce mixedCovector c) := by
 44590    intro hclosed
 44591    have hh := hclosed mixedPoint hpoint 1 0
 44592    rw [mixed_force_partial_one_zero,mixed_force_partial_zero_one] at hh
 44593    norm_num [mixedPoint] at hh
 44594    exact hc (by linarith)
 44595  
 44596  /-- No smooth symmetric conserved tensor realizes this response on every null
 44597  direction in any open neighborhood of mixedPoint. The conclusion allows all
 44598  variable trace completions; the background metric remains fixed. -/
 44599  theorem mixed_no_conserved_null_response (U : Set Coordinate4) (hU : IsOpen U)
 44600      (hpoint : mixedPoint∈U) (c : ℝ) (hc : c≠0) :
 44601      ¬∃ T : TensorField4,
 44602        SmoothMatrixOn U T ∧
 44603        (∀ x∈U, (T x)ᵀ=T x) ∧
 44604        (∀ x∈U, ∀ d, tensorQuad eta4 d=0 →
 44605          tensorQuad (T x) d=c*(covectorRead (mixedCovector x) d)^2) ∧
 44606        (∀ x∈U, ∀ j, tensorFieldDivergence flatMetric flatConnection T x j=0) := by
 44607    rintro ⟨T,hT,hs,hn,hdiv⟩
 44608    have hw : SmoothVectorOn U mixedCovector := by
 44609      intro j
 44610      exact (mixed_covector_smooth j).mono (subset_univ U)
 44611    have hclosed : ClosedCovectorOn U mixedCovector :=
 44612      fun x _ => mixed_covector_closed x (mem_univ x)
 44613    exact mixed_force_not_closed U hpoint c hc
 44614      (conserved_null_response_closed_force U hU mixedCovector c T hw hclosed hT hs hn hdiv)
 44615  
 44616  /-- A variable trace repairs the older growing-potential control without changing
 44617  its null response. This does not assert any entropy-area equality. -/
 44618  def growingTraceCorrection (c : ℝ) (x : Coordinate4) : ℝ := -c*growingPotential x
 44619  
 44620  theorem growing_trace_correction_smooth (c : ℝ) :
 44621      ContDiffOn ℝ ∞ (growingTraceCorrection c) univ := by
 44622    unfold growingTraceCorrection growingPotential
 44623    fun_prop
 44624  
 44625  theorem growing_flat_divergence (x : Coordinate4) :
 44626      covectorDivergence flatMetric flatConnection growingTimeCovector x=1 := by
 44627    unfold covectorDivergence
 44628    simp only [Fin.sum_univ_four]
 44629    norm_num [flatMetric,eta4,flat_covector_derivative,growing_time_partial,
 44630      timeCovector,Matrix.diagonal_apply,Matrix.cons_val_two,Matrix.cons_val_three,Fin.isValue]
 44631  
 44632  theorem growing_flat_force (c : ℝ) (x : Coordinate4) (j : Fin 4) :
 44633      flatForce growingTimeCovector c x j=c*x 0*timeCovector j := by
 44634    rw [flatForce,growing_flat_divergence]
 44635    change c*(1*(x 0*timeCovector j))=_
 44636    ring
 44637  
 44638  theorem growing_trace_gradient (c : ℝ) (x : Coordinate4) (j : Fin 4) :
 44639      coordinatePartial (growingTraceCorrection c) x j=
 44640        -flatForce growingTimeCovector c x j := by
 44641    change coordinatePartial (fun y : Coordinate4 => (-c)*growingPotential y) x j=_
 44642    rw [coordinatePartial_mul _ _ x (differentiableAt_const (-c))
 44643      (by unfold growingPotential; fun_prop) j]
 44644    have hz : coordinatePartial (fun _ : Coordinate4 => -c) x j=0 := by
 44645      simp [coordinatePartial]
 44646    rw [hz,zero_mul,zero_add]
 44647    have hp := congrFun (congrFun growing_potential_covector x) j
 44648    change coordinatePartial growingPotential x j=growingTimeCovector x j at hp
 44649    rw [hp,flatForce,growing_flat_divergence]
 44650    ring
 44651  
 44652  theorem growing_trace_completed_conserved (c : ℝ) :
 44653      ∀ x∈(univ : Set Coordinate4), ∀ j,
 44654        tensorFieldDivergence flatMetric flatConnection
 44655          (traceCompletedStress growingTimeCovector c (growingTraceCorrection c)) x j=0 := by
 44656    apply (completed_conserved_iff_gradient univ isOpen_univ growingTimeCovector c
 44657      (growingTraceCorrection c) growing_time_smooth growing_time_closed
 44658      (growing_trace_correction_smooth c)).2
 44659    intro x _ j
 44660    exact growing_trace_gradient c x j
 44661  
 44662  theorem growing_trace_completed_null_response (c : ℝ) (x d : Coordinate4)
 44663      (hd : tensorQuad eta4 d=0) :
 44664      tensorQuad (traceCompletedStress growingTimeCovector c (growingTraceCorrection c) x) d=
 44665        c*(covectorRead (growingTimeCovector x) d)^2 :=
 44666    trace_completed_null growingTimeCovector c (growingTraceCorrection c) x d hd
 44667  
 44668  /-- The uncompleted tensor fails conservation for nonzero coupling, while the
 44669  previous theorem constructs a completion with exactly the same null response. -/
 44670  theorem growing_uncompleted_not_conserved (c : ℝ) (hc : c≠0) :
 44671      tensorFieldDivergence flatMetric flatConnection
 44672        (flatCovectorStress growingTimeCovector c) timeCovector 0≠0 := by
 44673    rw [flat_stress_divergence univ isOpen_univ growingTimeCovector c
 44674      growing_time_smooth growing_time_closed timeCovector (mem_univ _) 0,
 44675      growing_flat_divergence]
 44676    simpa [growingTimeCovector,timeCovector] using hc
 44677  
 44678  #print axioms mixedPotential
 44679  #print axioms mixedCovector
 44680  #print axioms mixedPoint
 44681  #print axioms mixed_potential_smooth
 44682  #print axioms mixed_covector_smooth
 44683  #print axioms mixed_potential_covector
 44684  #print axioms mixed_covector_closed
 44685  #print axioms mixed_covector_partial
 44686  #print axioms mixed_covector_divergence
 44687  #print axioms mixed_force_formula
 44688  #print axioms mixed_force_partial_one_zero
 44689  #print axioms mixed_force_partial_zero_one
 44690  #print axioms mixed_force_curl
 44691  #print axioms mixed_force_not_closed
 44692  #print axioms mixed_no_conserved_null_response
 44693  #print axioms growingTraceCorrection
 44694  #print axioms growing_trace_correction_smooth
 44695  #print axioms growing_flat_divergence
 44696  #print axioms growing_flat_force
 44697  #print axioms growing_trace_gradient
 44698  #print axioms growing_trace_completed_conserved
 44699  #print axioms growing_trace_completed_null_response
 44700  #print axioms growing_uncompleted_not_conserved
 44701  end
 44702  end ChatgptAudit.Completion042
 44703  ''',
 44704      "TGLExt/SummableNullIntegrability.lean":
 44705  r'''-- ---------------------------------------------------------------------
 44706  -- PEDRA DA BANCADA CHATGPT — ENTREGA_042 (06/09/2026), transposta em 06/09/2026
 44707  -- Lote 042..043 (complementos a ORDEM_009; ORDEM_008 cumprida: zero instancias anonimas, lote compilado
 44708  --   junto em diretorio limpo). 042: COMPLETAMENTO CONSERVADO DA RESPOSTA NULA — criterio completo, na
 44709  --   familia e fundo plano fixados, para a resposta nula admitir fonte conservada: toda fonte suave simetrica
 44710  --   com T(d,d) = c[w(d)]^2 nos nulos e S + f g com S = c(w x w - g^{-1}(w,w) g/2); conservacao <=> df = -c(div w) w;
 44711  --   criterio = existencia de potencial suave; controle phi = t^2/2 admite; CONTRAEXEMPLO phi = t^2 x exclui toda
 44712  --   fonte conservada (inclusive traco variavel) num aberto. 043: TELA EFETIVA DE JACOBI e calor construido —
 44713  --   habitante explicito de EquilibriumScreenData so com (a,c) da metrica (perfis de Riccati; campo nulo,
 44714  --   geodesico, gradiente diag(0,q_a,q_c,0)); opticalScreenHeat = constructedHeat, igual a opticalHeat041 como
 44715  --   germe em t -> 0-; sem casamento: lim D/t^2 = kappa[eta(a+c) - 2 pi m]/(4 pi); com casamento: lim D/t^4 =
 44716  --   kappa eta (a^2+c^2)/(24 pi) > 0 — a igualdade finita exata FALHA, o balanco infinitesimal fica.
 44717  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: familia especificada; L, area fisica, retorno estabilizador,
 44718  --   materia/geometria/normalizacao e reconstrucao geral OPEN.
 44719  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 10/10 + 10/10; 2/2 auditores exit 0;
 44720  --   recompilacao INDEPENDENTE 8/8, axiomas no trio; guarda de colisao; enunciados lidos.
 44721  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito).
 44722  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 44723  -- ---------------------------------------------------------------------
 44724  import TGLExt.NonintegrablePotential
 44725  import TGLExt.SummableGravityControls
 44726  
 44727  set_option autoImplicit false
 44728  
 44729  namespace ChatgptAudit.Completion042
 44730  open Matrix Filter Topology Set TGLExt ChatgptAudit.Coherent023 ChatgptAudit.Response028
 44731  open scoped ContDiff
 44732  noncomputable section
 44733  
 44734  /-- Realization of the already computed summable response on the chosen flat
 44735  background. The field w and the background remain inputs. -/
 44736  def HasSummableNullRealization (U : Set Coordinate4) (w : CovectorField4)
 44737      (b : SummableAmplitude) : Prop :=
 44738    ∃ T : TensorField4, SmoothMatrixOn U T ∧
 44739      (∀ x ∈ U, (T x)ᵀ = T x) ∧
 44740      (∀ x ∈ U, ∀ d, tensorQuad eta4 d = 0 →
 44741        amplitudeResponse b (covectorRead (w x) d) = -Real.pi * tensorQuad (T x) d) ∧
 44742      (∀ x ∈ U, ∀ j, tensorFieldDivergence flatMetric flatConnection T x j = 0)
 44743  
 44744  /-- The conversion factor is fixed by the existing summable response. -/
 44745  theorem amplitude_response_null_value_iff (b : SummableAmplitude) (frequency value : ℝ) :
 44746      amplitudeResponse b frequency = -Real.pi * value ↔
 44747        value = amplitudeCoupling b * frequency^2 := by
 44748    have he : amplitudeResponse b frequency =
 44749        -Real.pi * (amplitudeCoupling b * frequency^2) := by
 44750      unfold amplitudeResponse amplitudeCoupling
 44751      field_simp [Real.pi_ne_zero]
 44752    rw [he]
 44753    constructor
 44754    · intro h
 44755      exact (mul_left_cancel₀ (neg_ne_zero.mpr Real.pi_ne_zero) h).symm
 44756    · intro h
 44757      rw [h]
 44758  
 44759  theorem summable_coupling_positive (b : SummableAmplitude) (hb : 0 < amplitudeMass b) :
 44760      0 < amplitudeCoupling b := by
 44761    unfold amplitudeCoupling
 44762    exact div_pos (mul_pos (Real.log_pos (by norm_num : (1 : ℝ) < 2)) hb) Real.pi_pos
 44763  
 44764  theorem summable_null_realization_iff (U : Set Coordinate4) (w : CovectorField4)
 44765      (b : SummableAmplitude) :
 44766      HasSummableNullRealization U w b ↔
 44767        HasConservedNullRealization U w (amplitudeCoupling b) := by
 44768    constructor
 44769    · rintro ⟨T,hT,hs,hn,hdiv⟩
 44770      refine ⟨T,hT,hs,?_,hdiv⟩
 44771      intro x hx d hd
 44772      exact (amplitude_response_null_value_iff b (covectorRead (w x) d)
 44773        (tensorQuad (T x) d)).1 (hn x hx d hd)
 44774    · rintro ⟨T,hT,hs,hn,hdiv⟩
 44775      refine ⟨T,hT,hs,?_,hdiv⟩
 44776      intro x hx d hd
 44777      exact (amplitude_response_null_value_iff b (covectorRead (w x) d)
 44778        (tensorQuad (T x) d)).2 (hn x hx d hd)
 44779  
 44780  theorem summable_null_realization_iff_potential (U : Set Coordinate4) (hU : IsOpen U)
 44781      (w : CovectorField4) (b : SummableAmplitude)
 44782      (hw : SmoothVectorOn U w) (hclosed : ClosedCovectorOn U w) :
 44783      HasSummableNullRealization U w b ↔
 44784        ∃ f : Coordinate4 → ℝ, ContDiffOn ℝ ∞ f U ∧
 44785          ∀ x ∈ U, ∀ j, coordinatePartial f x j =
 44786            -flatForce w (amplitudeCoupling b) x j :=
 44787    (summable_null_realization_iff U w b).trans
 44788      (conserved_null_realization_iff_potential U hU w (amplitudeCoupling b) hw hclosed)
 44789  
 44790  /-- Every smooth symmetric conserved candidate is excluded, including all
 44791  variable traces, for this field on a neighborhood of mixedPoint. -/
 44792  theorem mixed_no_summable_null_realization (U : Set Coordinate4) (hU : IsOpen U)
 44793      (hpoint : mixedPoint ∈ U) (b : SummableAmplitude) (hb : 0 < amplitudeMass b) :
 44794      ¬ HasSummableNullRealization U mixedCovector b := by
 44795    intro h
 44796    exact mixed_no_conserved_null_response U hU hpoint (amplitudeCoupling b)
 44797      (ne_of_gt (summable_coupling_positive b hb))
 44798      ((summable_null_realization_iff U mixedCovector b).1 h)
 44799  
 44800  /-- The limiting coefficient is identified by the established entropy theorem,
 44801  not by defining entropy in terms of a candidate tensor. -/
 44802  theorem summable_entropy_limit_iff_response (b : SummableAmplitude) (frequency value : ℝ) :
 44803      Tendsto (fun t => amplitudeEntropyIncrement b (frequency*t) / t^2)
 44804        (𝓝[<] 0) (𝓝 (-Real.pi * value)) ↔
 44805          amplitudeResponse b frequency = -Real.pi * value := by
 44806    constructor
 44807    · intro h
 44808      exact tendsto_nhds_unique (amplitude_entropy_quadratic_limit b frequency) h
 44809    · intro h
 44810      rw [← h]
 44811      exact amplitude_entropy_quadratic_limit b frequency
 44812  
 44813  /-- The obstruction stated directly for the actual summable entropy limits. -/
 44814  theorem mixed_no_summable_entropy_limit (U : Set Coordinate4) (hU : IsOpen U)
 44815      (hpoint : mixedPoint ∈ U) (b : SummableAmplitude) (hb : 0 < amplitudeMass b) :
 44816      ¬ ∃ T : TensorField4, SmoothMatrixOn U T ∧
 44817        (∀ x ∈ U, (T x)ᵀ = T x) ∧
 44818        (∀ x ∈ U, ∀ d, tensorQuad eta4 d = 0 →
 44819          Tendsto (fun t => amplitudeEntropyIncrement b
 44820            (covectorRead (mixedCovector x) d * t) / t^2)
 44821            (𝓝[<] 0) (𝓝 (-Real.pi * tensorQuad (T x) d))) ∧
 44822        (∀ x ∈ U, ∀ j, tensorFieldDivergence flatMetric flatConnection T x j = 0) := by
 44823    rintro ⟨T,hT,hs,hlimit,hdiv⟩
 44824    apply mixed_no_summable_null_realization U hU hpoint b hb
 44825    refine ⟨T,hT,hs,?_,hdiv⟩
 44826    intro x hx d hd
 44827    exact (summable_entropy_limit_iff_response b (covectorRead (mixedCovector x) d)
 44828      (tensorQuad (T x) d)).1 (hlimit x hx d hd)
 44829  
 44830  /-- A nonzero summable profile already present in the library witnesses the
 44831  nonvacuous amplitude regime of the obstruction. -/
 44832  theorem mixed_geometric_no_summable_realization (U : Set Coordinate4)
 44833      (hU : IsOpen U) (hpoint : mixedPoint ∈ U) :
 44834      ¬ HasSummableNullRealization U mixedCovector geometricAmplitude := by
 44835    apply mixed_no_summable_null_realization U hU hpoint geometricAmplitude
 44836    rw [geometric_amplitude_mass]
 44837    norm_num
 44838  
 44839  theorem growing_summable_null_response (b : SummableAmplitude) (x d : Coordinate4)
 44840      (hd : tensorQuad eta4 d = 0) :
 44841      amplitudeResponse b (covectorRead (growingTimeCovector x) d) =
 44842        -Real.pi * tensorQuad
 44843          (traceCompletedStress growingTimeCovector (amplitudeCoupling b)
 44844            (growingTraceCorrection (amplitudeCoupling b)) x) d :=
 44845    (amplitude_response_null_value_iff b (covectorRead (growingTimeCovector x) d) _).2
 44846      (growing_trace_completed_null_response (amplitudeCoupling b) x d hd)
 44847  
 44848  /-- The growing field has an explicit conserved completion for every summable
 44849  amplitude; its uncompleted representative alone was not conserved. -/
 44850  theorem growing_summable_null_realization (b : SummableAmplitude) :
 44851      HasSummableNullRealization univ growingTimeCovector b := by
 44852    refine ⟨traceCompletedStress growingTimeCovector (amplitudeCoupling b)
 44853      (growingTraceCorrection (amplitudeCoupling b)),
 44854      trace_completed_smooth univ growingTimeCovector (amplitudeCoupling b)
 44855        (growingTraceCorrection (amplitudeCoupling b)) growing_time_smooth
 44856        (growing_trace_correction_smooth (amplitudeCoupling b)),?_,?_,
 44857      growing_trace_completed_conserved (amplitudeCoupling b)⟩
 44858    · intro x _
 44859      exact trace_completed_symmetric growingTimeCovector (amplitudeCoupling b)
 44860        (growingTraceCorrection (amplitudeCoupling b)) x
 44861    · intro x _ d hd
 44862      exact growing_summable_null_response b x d hd
 44863  
 44864  /-- The zero response is realized by the zero tensor for every supplied field,
 44865  without any regularity assumption on that field. -/
 44866  theorem zero_amplitude_summable_null_realization (U : Set Coordinate4) (w : CovectorField4) :
 44867      HasSummableNullRealization U w zeroAmplitude := by
 44868    refine ⟨(fun _ => 0),?_,?_,?_,?_⟩
 44869    · exact fun _ _ => contDiffOn_const
 44870    · intro x _
 44871      exact Matrix.transpose_zero
 44872    · intro x _ d _
 44873      rw [zero_amplitude_response]
 44874      simp [tensorQuad]
 44875    · intro x _ j
 44876      simp [tensorFieldDivergence, tensorJetDivergence, covariantTensorJet,
 44877        tensorFieldJet, coordinatePartial]
 44878  
 44879  #print axioms HasSummableNullRealization
 44880  #print axioms amplitude_response_null_value_iff
 44881  #print axioms summable_coupling_positive
 44882  #print axioms summable_null_realization_iff
 44883  #print axioms summable_null_realization_iff_potential
 44884  #print axioms mixed_no_summable_null_realization
 44885  #print axioms summable_entropy_limit_iff_response
 44886  #print axioms mixed_no_summable_entropy_limit
 44887  #print axioms mixed_geometric_no_summable_realization
 44888  #print axioms growing_summable_null_response
 44889  #print axioms growing_summable_null_realization
 44890  #print axioms zero_amplitude_summable_null_realization
 44891  
 44892  end
 44893  end ChatgptAudit.Completion042
 44894  ''',
 44895      "TGLExt/JacobiRiccatiProfile.lean":
 44896  r'''-- ---------------------------------------------------------------------
 44897  -- PEDRA DA BANCADA CHATGPT — ENTREGA_043 (06/09/2026), transposta em 06/09/2026
 44898  -- Lote 042..043 (complementos a ORDEM_009; ORDEM_008 cumprida: zero instancias anonimas, lote compilado
 44899  --   junto em diretorio limpo). 042: COMPLETAMENTO CONSERVADO DA RESPOSTA NULA — criterio completo, na
 44900  --   familia e fundo plano fixados, para a resposta nula admitir fonte conservada: toda fonte suave simetrica
 44901  --   com T(d,d) = c[w(d)]^2 nos nulos e S + f g com S = c(w x w - g^{-1}(w,w) g/2); conservacao <=> df = -c(div w) w;
 44902  --   criterio = existencia de potencial suave; controle phi = t^2/2 admite; CONTRAEXEMPLO phi = t^2 x exclui toda
 44903  --   fonte conservada (inclusive traco variavel) num aberto. 043: TELA EFETIVA DE JACOBI e calor construido —
 44904  --   habitante explicito de EquilibriumScreenData so com (a,c) da metrica (perfis de Riccati; campo nulo,
 44905  --   geodesico, gradiente diag(0,q_a,q_c,0)); opticalScreenHeat = constructedHeat, igual a opticalHeat041 como
 44906  --   germe em t -> 0-; sem casamento: lim D/t^2 = kappa[eta(a+c) - 2 pi m]/(4 pi); com casamento: lim D/t^4 =
 44907  --   kappa eta (a^2+c^2)/(24 pi) > 0 — a igualdade finita exata FALHA, o balanco infinitesimal fica.
 44908  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: familia especificada; L, area fisica, retorno estabilizador,
 44909  --   materia/geometria/normalizacao e reconstrucao geral OPEN.
 44910  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 10/10 + 10/10; 2/2 auditores exit 0;
 44911  --   recompilacao INDEPENDENTE 8/8, axiomas no trio; guarda de colisao; enunciados lidos.
 44912  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito).
 44913  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 44914  -- ---------------------------------------------------------------------
 44915  import TGLExt.OpticalAreaFreedom
 44916  
 44917  set_option autoImplicit false
 44918  set_option maxHeartbeats 2000000
 44919  namespace ChatgptAudit.Optical043
 44920  open Matrix Filter Set TGLExt ChatgptAudit ChatgptAudit.Optical036
 44921  open scoped Topology ContDiff
 44922  noncomputable section
 44923  
 44924  /-- The affine null coordinate of the fixed plane-wave chart. -/
 44925  def opticalPhaseCoordinate (x : Coordinate4) : ℝ := x 0+x 3
 44926  
 44927  /-- The logarithmic Jacobi rate, used only away from zeros in differential claims. -/
 44928  def jacobiLogDerivative (a t : ℝ) : ℝ :=
 44929    jacobiOscillatorVelocity a t / jacobiOscillator a t
 44930  
 44931  /-- An open domain excluding all zeros of the two chosen Jacobi solutions. -/
 44932  def opticalCongruenceDomain (a c : ℝ) : Set Coordinate4 :=
 44933    {x | jacobiOscillator a (opticalPhaseCoordinate x)≠0 ∧
 44934      jacobiOscillator c (opticalPhaseCoordinate x)≠0}
 44935  
 44936  theorem optical_phase_coordinate_contDiff : ContDiff ℝ ∞ opticalPhaseCoordinate := by
 44937    unfold opticalPhaseCoordinate
 44938    fun_prop
 44939  
 44940  theorem optical_phase_coordinate_hasFDerivAt (x : Coordinate4) :
 44941      HasFDerivAt opticalPhaseCoordinate
 44942        ((ContinuousLinearMap.proj (0:Fin 4) : Coordinate4 →L[ℝ] ℝ)+
 44943          (ContinuousLinearMap.proj (3:Fin 4) : Coordinate4 →L[ℝ] ℝ)) x := by
 44944    exact (hasFDerivAt_apply (𝕜 := ℝ) 0 x).add (hasFDerivAt_apply (𝕜 := ℝ) 3 x)
 44945  
 44946  theorem optical_phase_coordinate_central (t : ℝ) :
 44947      opticalPhaseCoordinate (centralNullCurve t)=t := by
 44948    change t*(1/2:ℝ)+t*(1/2:ℝ)=t
 44949    ring
 44950  
 44951  theorem jacobi_oscillator_smooth (a : ℝ) : ContDiff ℝ ∞ (jacobiOscillator a) := by
 44952    unfold jacobiOscillator
 44953    fun_prop
 44954  
 44955  theorem jacobi_velocity_smooth (a : ℝ) : ContDiff ℝ ∞ (jacobiOscillatorVelocity a) := by
 44956    unfold jacobiOscillatorVelocity
 44957    fun_prop
 44958  
 44959  theorem jacobi_log_derivative_zero (a : ℝ) : jacobiLogDerivative a 0=0 := by
 44960    simp [jacobiLogDerivative,jacobiOscillator,jacobiOscillatorVelocity]
 44961  
 44962  theorem jacobi_log_derivative_mul (a t : ℝ) (ht : jacobiOscillator a t≠0) :
 44963      jacobiLogDerivative a t*jacobiOscillator a t=jacobiOscillatorVelocity a t := by
 44964    exact div_mul_cancel₀ _ ht
 44965  
 44966  theorem jacobi_log_derivative_hasDerivAt (a : ℝ) (ha : 0≤a) (t : ℝ)
 44967      (ht : jacobiOscillator a t≠0) :
 44968      HasDerivAt (jacobiLogDerivative a) (-a-(jacobiLogDerivative a t)^2) t := by
 44969    have h := (jacobi_oscillator_velocity_hasDerivAt a ha t).div
 44970      (jacobi_oscillator_hasDerivAt a t) ht
 44971    apply h.congr_deriv
 44972    unfold jacobiLogDerivative
 44973    field_simp [ht]
 44974  
 44975  theorem jacobi_log_derivative_contDiffAt (a t : ℝ) (ht : jacobiOscillator a t≠0) :
 44976      ContDiffAt ℝ ∞ (jacobiLogDerivative a) t :=
 44977    (jacobi_velocity_smooth a).contDiffAt.div (jacobi_oscillator_smooth a).contDiffAt ht
 44978  
 44979  theorem jacobi_log_profile_smooth (a : ℝ) (U : Set Coordinate4)
 44980      (hU : ∀ x∈U, jacobiOscillator a (opticalPhaseCoordinate x)≠0) :
 44981      ContDiffOn ℝ ∞ (fun x => jacobiLogDerivative a (opticalPhaseCoordinate x)) U := by
 44982    have hn : ContDiff ℝ ∞ (fun x => jacobiOscillatorVelocity a (opticalPhaseCoordinate x)) :=
 44983      (jacobi_velocity_smooth a).comp optical_phase_coordinate_contDiff
 44984    have hd : ContDiff ℝ ∞ (fun x => jacobiOscillator a (opticalPhaseCoordinate x)) :=
 44985      (jacobi_oscillator_smooth a).comp optical_phase_coordinate_contDiff
 44986    exact hn.contDiffOn.div hd.contDiffOn hU
 44987  
 44988  theorem optical_congruence_domain_open (a c : ℝ) :
 44989      IsOpen (opticalCongruenceDomain a c) := by
 44990    have ha : Continuous (fun x => jacobiOscillator a (opticalPhaseCoordinate x)) :=
 44991      ((jacobi_oscillator_smooth a).comp optical_phase_coordinate_contDiff).continuous
 44992    have hc : Continuous (fun x => jacobiOscillator c (opticalPhaseCoordinate x)) :=
 44993      ((jacobi_oscillator_smooth c).comp optical_phase_coordinate_contDiff).continuous
 44994    exact (isOpen_ne.preimage ha).inter (isOpen_ne.preimage hc)
 44995  
 44996  theorem optical_congruence_domain_origin (a c : ℝ) :
 44997      (0:Coordinate4)∈opticalCongruenceDomain a c := by
 44998    simp [opticalCongruenceDomain,opticalPhaseCoordinate,jacobiOscillator]
 44999  
 45000  theorem optical_congruence_domain_central_iff (a c t : ℝ) :
 45001      centralNullCurve t∈opticalCongruenceDomain a c ↔
 45002        jacobiOscillator a t≠0 ∧ jacobiOscillator c t≠0 := by
 45003    simp only [opticalCongruenceDomain,Set.mem_setOf_eq,optical_phase_coordinate_central]
 45004  
 45005  theorem optical_congruence_domain_eventually (a c : ℝ) :
 45006      ∀ᶠ t in 𝓝 (0:ℝ), centralNullCurve t∈opticalCongruenceDomain a c := by
 45007    have hp : centralNullCurve 0∈opticalCongruenceDomain a c := by
 45008      simpa only [centralNullCurve,zero_smul] using optical_congruence_domain_origin a c
 45009    exact (central_curve_derivative 0).continuousAt.eventually
 45010      ((optical_congruence_domain_open a c).mem_nhds hp)
 45011  
 45012  #print axioms opticalPhaseCoordinate
 45013  #print axioms jacobiLogDerivative
 45014  #print axioms opticalCongruenceDomain
 45015  #print axioms optical_phase_coordinate_contDiff
 45016  #print axioms optical_phase_coordinate_hasFDerivAt
 45017  #print axioms optical_phase_coordinate_central
 45018  #print axioms jacobi_oscillator_smooth
 45019  #print axioms jacobi_velocity_smooth
 45020  #print axioms jacobi_log_derivative_zero
 45021  #print axioms jacobi_log_derivative_mul
 45022  #print axioms jacobi_log_derivative_hasDerivAt
 45023  #print axioms jacobi_log_derivative_contDiffAt
 45024  #print axioms jacobi_log_profile_smooth
 45025  #print axioms optical_congruence_domain_open
 45026  #print axioms optical_congruence_domain_origin
 45027  #print axioms optical_congruence_domain_central_iff
 45028  #print axioms optical_congruence_domain_eventually
 45029  end
 45030  end ChatgptAudit.Optical043
 45031  ''',
 45032      "TGLExt/OpticalNullCongruence.lean":
 45033  r'''-- ---------------------------------------------------------------------
 45034  -- PEDRA DA BANCADA CHATGPT — ENTREGA_043 (06/09/2026), transposta em 06/09/2026
 45035  -- Lote 042..043 (complementos a ORDEM_009; ORDEM_008 cumprida: zero instancias anonimas, lote compilado
 45036  --   junto em diretorio limpo). 042: COMPLETAMENTO CONSERVADO DA RESPOSTA NULA — criterio completo, na
 45037  --   familia e fundo plano fixados, para a resposta nula admitir fonte conservada: toda fonte suave simetrica
 45038  --   com T(d,d) = c[w(d)]^2 nos nulos e S + f g com S = c(w x w - g^{-1}(w,w) g/2); conservacao <=> df = -c(div w) w;
 45039  --   criterio = existencia de potencial suave; controle phi = t^2/2 admite; CONTRAEXEMPLO phi = t^2 x exclui toda
 45040  --   fonte conservada (inclusive traco variavel) num aberto. 043: TELA EFETIVA DE JACOBI e calor construido —
 45041  --   habitante explicito de EquilibriumScreenData so com (a,c) da metrica (perfis de Riccati; campo nulo,
 45042  --   geodesico, gradiente diag(0,q_a,q_c,0)); opticalScreenHeat = constructedHeat, igual a opticalHeat041 como
 45043  --   germe em t -> 0-; sem casamento: lim D/t^2 = kappa[eta(a+c) - 2 pi m]/(4 pi); com casamento: lim D/t^4 =
 45044  --   kappa eta (a^2+c^2)/(24 pi) > 0 — a igualdade finita exata FALHA, o balanco infinitesimal fica.
 45045  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: familia especificada; L, area fisica, retorno estabilizador,
 45046  --   materia/geometria/normalizacao e reconstrucao geral OPEN.
 45047  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 10/10 + 10/10; 2/2 auditores exit 0;
 45048  --   recompilacao INDEPENDENTE 8/8, axiomas no trio; guarda de colisao; enunciados lidos.
 45049  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito).
 45050  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 45051  -- ---------------------------------------------------------------------
 45052  import TGLExt.JacobiRiccatiProfile
 45053  
 45054  set_option autoImplicit false
 45055  set_option maxHeartbeats 8000000
 45056  set_option maxRecDepth 4096
 45057  
 45058  namespace ChatgptAudit.Optical043
 45059  open Matrix Filter Topology Set TGLExt ChatgptAudit ChatgptAudit.Wave029 ChatgptAudit.Optical036
 45060  open scoped ContDiff Matrix.Norms.Elementwise
 45061  noncomputable section
 45062  
 45063  /-- The Jacobi rate pulled back to the existing affine null coordinate. -/
 45064  def opticalRate (a : ℝ) (x : Coordinate4) : ℝ :=
 45065    jacobiLogDerivative a (opticalPhaseCoordinate x)
 45066  
 45067  /-- The longitudinal correction required by the full plane-wave null equation. -/
 45068  def opticalLongitudinalCorrection (a c : ℝ) (x : Coordinate4) : ℝ :=
 45069    ((opticalRate a x ^ 2 - a) * (x 1)^2 +
 45070      (opticalRate c x ^ 2 - c) * (x 2)^2) / 2
 45071  
 45072  /-- A congruence field in the original coordinates, not just a tangent on one ray. -/
 45073  def opticalNullVelocity (a c : ℝ) (x : Coordinate4) : Coordinate4 :=
 45074    ![1/2 + opticalLongitudinalCorrection a c x,
 45075      opticalRate a x * x 1, opticalRate c x * x 2,
 45076      1/2 - opticalLongitudinalCorrection a c x]
 45077  
 45078  def opticalCubicProfile (a c : ℝ) (x : Coordinate4) : ℝ :=
 45079    opticalRate a x ^ 3 * (x 1)^2 + opticalRate c x ^ 3 * (x 2)^2
 45080  
 45081  /-- The complete covariant derivative, including its longitudinal entries. -/
 45082  def opticalNullGradientMatrix (a c : ℝ) (x : Coordinate4) : Tensor4 :=
 45083    !![-opticalCubicProfile a c x, opticalRate a x ^ 2 * x 1,
 45084        opticalRate c x ^ 2 * x 2, -opticalCubicProfile a c x;
 45085      -(opticalRate a x ^ 2 * x 1), opticalRate a x, 0, -(opticalRate a x ^ 2 * x 1);
 45086      -(opticalRate c x ^ 2 * x 2), 0, opticalRate c x, -(opticalRate c x ^ 2 * x 2);
 45087      opticalCubicProfile a c x, -(opticalRate a x ^ 2 * x 1),
 45088        -(opticalRate c x ^ 2 * x 2), opticalCubicProfile a c x]
 45089  
 45090  theorem optical_rate_central (a t : ℝ) :
 45091      opticalRate a (centralNullCurve t) = jacobiLogDerivative a t := by
 45092    unfold opticalRate
 45093    rw [optical_phase_coordinate_central]
 45094  
 45095  theorem optical_rate_hasFDerivAt (a : ℝ) (ha : 0 ≤ a) (x : Coordinate4)
 45096      (hx : jacobiOscillator a (opticalPhaseCoordinate x) ≠ 0) :
 45097      HasFDerivAt (opticalRate a)
 45098        ((-a - opticalRate a x ^ 2) •
 45099          ((ContinuousLinearMap.proj (0 : Fin 4) : Coordinate4 →L[ℝ] ℝ) +
 45100            (ContinuousLinearMap.proj (3 : Fin 4) : Coordinate4 →L[ℝ] ℝ))) x := by
 45101    exact (jacobi_log_derivative_hasDerivAt a ha (opticalPhaseCoordinate x) hx).comp_hasFDerivAt
 45102      x (optical_phase_coordinate_hasFDerivAt x)
 45103  
 45104  theorem optical_rate_partial (a : ℝ) (ha : 0 ≤ a) (x : Coordinate4)
 45105      (hx : jacobiOscillator a (opticalPhaseCoordinate x) ≠ 0) (i : Fin 4) :
 45106      coordinatePartial (opticalRate a) x i =
 45107        (-a - opticalRate a x ^ 2) *
 45108          ((Pi.single i (1 : ℝ) : Coordinate4) 0 + (Pi.single i (1 : ℝ) : Coordinate4) 3) := by
 45109    unfold coordinatePartial
 45110    rw [(optical_rate_hasFDerivAt a ha x hx).fderiv]
 45111    simp [mul_add]
 45112  
 45113  theorem optical_longitudinal_smooth (a c : ℝ) :
 45114      ContDiffOn ℝ ∞ (opticalLongitudinalCorrection a c) (opticalCongruenceDomain a c) := by
 45115    have hA : ContDiffOn ℝ ∞ (opticalRate a) (opticalCongruenceDomain a c) :=
 45116      jacobi_log_profile_smooth a _ (fun _ hx => hx.1)
 45117    have hC : ContDiffOn ℝ ∞ (opticalRate c) (opticalCongruenceDomain a c) :=
 45118      jacobi_log_profile_smooth c _ (fun _ hx => hx.2)
 45119    unfold opticalLongitudinalCorrection
 45120    fun_prop
 45121  
 45122  theorem optical_null_velocity_smooth (a c : ℝ) :
 45123      SmoothVectorOn (opticalCongruenceDomain a c) (opticalNullVelocity a c) := by
 45124    have hA : ContDiffOn ℝ ∞ (opticalRate a) (opticalCongruenceDomain a c) :=
 45125      jacobi_log_profile_smooth a _ (fun _ hx => hx.1)
 45126    have hC : ContDiffOn ℝ ∞ (opticalRate c) (opticalCongruenceDomain a c) :=
 45127      jacobi_log_profile_smooth c _ (fun _ hx => hx.2)
 45128    have hB := optical_longitudinal_smooth a c
 45129    intro i
 45130    fin_cases i <;> dsimp [opticalNullVelocity] <;> fun_prop
 45131  
 45132  theorem optical_null_velocity_frequency (a c : ℝ) (x : Coordinate4) :
 45133      opticalNullVelocity a c x 0 + opticalNullVelocity a c x 3 = 1 := by
 45134    change (1/2 + opticalLongitudinalCorrection a c x) +
 45135      (1/2 - opticalLongitudinalCorrection a c x) = 1
 45136    ring
 45137  
 45138  theorem optical_null_velocity_nonzero (a c : ℝ) (x : Coordinate4) :
 45139      opticalNullVelocity a c x ≠ 0 := by
 45140    intro hz
 45141    have h := optical_null_velocity_frequency a c x
 45142    rw [hz] at h
 45143    norm_num at h
 45144  
 45145  /-- Nullity is algebraic. Differential conclusions below are restricted to the domain. -/
 45146  theorem optical_null_velocity_null (a c : ℝ) (x : Coordinate4) :
 45147      tensorQuad (frameMetricField (waveSolder a c) x) (opticalNullVelocity a c x) = 0 := by
 45148    have hw : Coherent023.covectorRead waveCovector (opticalNullVelocity a c x) = 1 := by
 45149      simpa [Coherent023.covectorRead, waveCovector, dotProduct, Fin.sum_univ_four] using
 45150        optical_null_velocity_frequency a c x
 45151    rw [wave_metric_formula]
 45152    have he : eta4 + waveProfile a c x • Matrix.vecMulVec waveCovector waveCovector =
 45153        eta4 - (-waveProfile a c x) • Matrix.vecMulVec waveCovector waveCovector := by
 45154      simp
 45155    rw [he, tensorQuad_sub_smul, Coherent023.outer_tensor_quad, hw]
 45156    change tensorQuad eta4
 45157      ![1/2 + opticalLongitudinalCorrection a c x,
 45158        opticalRate a x * x 1, opticalRate c x * x 2,
 45159        1/2 - opticalLongitudinalCorrection a c x] - (-waveProfile a c x) * 1^2 = 0
 45160    rw [tensorQuad_eta]
 45161    dsimp [opticalLongitudinalCorrection, waveProfile]
 45162    ring
 45163  
 45164  theorem optical_null_velocity_central (a c t : ℝ) :
 45165      opticalNullVelocity a c (centralNullCurve t) = centralNullDirection := by
 45166    ext i
 45167    fin_cases i <;>
 45168      simp [opticalNullVelocity, opticalLongitudinalCorrection,
 45169        centralNullCurve, centralNullDirection, Matrix.cons_val_two, Matrix.cons_val_three]
 45170  
 45171  theorem optical_null_velocity_origin (a c : ℝ) :
 45172      opticalNullVelocity a c 0 = centralNullDirection := by
 45173    simpa only [centralNullCurve, zero_smul] using optical_null_velocity_central a c 0
 45174  
 45175  theorem optical_longitudinal_partial (a c : ℝ) (ha : 0 ≤ a) (hc : 0 ≤ c)
 45176      (x : Coordinate4) (hx : x ∈ opticalCongruenceDomain a c) (i : Fin 4) :
 45177      coordinatePartial (opticalLongitudinalCorrection a c) x i =
 45178        (opticalRate a x * (-a - opticalRate a x ^ 2) * (x 1)^2 +
 45179          opticalRate c x * (-c - opticalRate c x ^ 2) * (x 2)^2) *
 45180            ((Pi.single i (1 : ℝ) : Coordinate4) 0 + (Pi.single i (1 : ℝ) : Coordinate4) 3) +
 45181        (opticalRate a x ^ 2 - a) * x 1 * (Pi.single i (1 : ℝ) : Coordinate4) 1 +
 45182        (opticalRate c x ^ 2 - c) * x 2 * (Pi.single i (1 : ℝ) : Coordinate4) 2 := by
 45183    have hA := ((optical_rate_hasFDerivAt a ha x hx.1).pow 2).sub_const a
 45184    have hC := ((optical_rate_hasFDerivAt c hc x hx.2).pow 2).sub_const c
 45185    have hB := ((hA.mul ((hasFDerivAt_apply (𝕜 := ℝ) 1 x).pow 2)).add
 45186      (hC.mul ((hasFDerivAt_apply (𝕜 := ℝ) 2 x).pow 2))).mul_const ((2 : ℝ)⁻¹)
 45187    change HasFDerivAt (fun y : Coordinate4 =>
 45188      ((opticalRate a y ^ 2 - a) * (y 1)^2 +
 45189        (opticalRate c y ^ 2 - c) * (y 2)^2) * (2 : ℝ)⁻¹) _ x at hB
 45190    have he : (fun y : Coordinate4 =>
 45191        ((opticalRate a y ^ 2 - a) * (y 1)^2 +
 45192          (opticalRate c y ^ 2 - c) * (y 2)^2) * (2 : ℝ)⁻¹) =
 45193        opticalLongitudinalCorrection a c := by
 45194      funext y
 45195      simp only [opticalLongitudinalCorrection, div_eq_mul_inv]
 45196    rw [he] at hB
 45197    unfold coordinatePartial
 45198    rw [hB.fderiv]
````
