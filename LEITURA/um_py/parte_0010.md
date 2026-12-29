<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 10 de 484 · reading edition, part 10 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 9.993 a 11.268 do um.py; bytes [725882, 796927) da fonte (o original exato desta faixa: `curl -L -r 725882-796926 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0009.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0011.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0010.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
  9993  #print axioms mixed_radius_smooth
  9994  #print axioms mixed_radius_first_jet
  9995  #print axioms mixed_z_smooth
  9996  #print axioms mixed_z_zero
  9997  #print axioms mixed_z_first_jet
  9998  #print axioms mixed_z_strict_bound
  9999  #print axioms mixed_weights_smooth
 10000  #print axioms mixed_weights_normalized
 10001  #print axioms mixed_weights_interior
 10002  #print axioms mixed_base_interior
 10003  #print axioms mixed_weights_zero
 10004  #print axioms mixed_weights_first_jet
 10005  #print axioms mixed_base_exp_formula
 10006  #print axioms mixed_base_log_ratio
 10007  #print axioms mixed_entropy_binary
 10008  #print axioms mixed_entropy_first_jet
 10009  #print axioms derivative_quadratic_clock_limit
 10010  #print axioms quadraticWeights
 10011  #print axioms quadratic_weights_smooth
 10012  #print axioms quadratic_weights_first_jet
 10013  #print axioms mixedCurve
 10014  #print axioms quadratic_tangent_zero
 10015  #print axioms quadratic_fisher_zero
 10016  #print axioms quadratic_relative_entropy_limit
 10017  #print axioms quadratic_entropy_limit
 10018  #print axioms quadratic_modular_increment_limit
 10019  #print axioms mixed_response_coefficient_negative
 10020  end
 10021  end ChatgptAudit.MixedQuadraticGibbs
 10022  ''',
 10023      "TGLExt/SmallTimeLocalDynamics.lean":
 10024  r'''-- ---------------------------------------------------------------------
 10025  -- PEDRA DA BANCADA CHATGPT — LOTE 063..066 (09/09/2026, noite), transposta em 10/09/2026 (ENTREGA_067 = elo do lote)
 10026  -- Os 21 modulos restantes da bancada (elos 83 -> 93 -> 98 da cadeia de copias integradas; 77 ja na v338).
 10027  --   063 (6 modulos, 113 teoremas): RESPOSTA GIBBS ANTES DA FONTE — protocolo misto (W = X + Z, medicao Z, s = v^2 t^2):
 10028  --     igualdade das respostas de entropia e energia de referencia na ordem quadratica; a fonte calculada da resposta com
 10029  --     conservacao por closed/wave; o seletor transporta o registro; O LIMITE LOCAL DE INTERACOES EXTENSIVAS (Lean);
 10030  --     a lei fisica de area e a metrica seguem entradas. [DERIVED, escrito]: Araki/GNS, tempo global, KMS no fecho C*.
 10031  --   065 (10 modulos, 108 teoremas): estabilidade do prefixo do caracter, resolucao finita, controle de malha do
 10032  --     registro, cotas de erro da resposta finita, precisao finita de Gibbs misto, janela de amostragem; METRICA DE
 10033  --     FISHER-LORENTZ SELECIONADA, variacao da densidade de materia escalar, ponte Fisher-Gibbs, CONSERVACAO sigma.
 10034  --   066 (5 modulos, 67 teoremas): sigma DOS MESMOS P (phi_j = sqrt(P_j/(1 - P_s))), resposta de Gibbs ASSINADA (dois
 10035  --     sinais com probabilidades positivas), esperanca negativa renormalizada, cobertura, reconstrucao por DEZ LIMITES
 10036  --     (SignedGibbsFiniteRecord); T e entrada; nao se identifica o observavel com stress de QFT.
 10037  --   Estatuto: [REAL] o compilado; [INPUT] a lei de area, a metrica, T, a acao/particao; [DERIVED + KNOWN] Araki, GNS,
 10038  --   KMS C*; [OPEN] correspondencia geral de selecao/materia/protocolo/area, realizacao interagente, anomalias, UV.
 10039  --   As ENTREGAS 067..087 sao MATEMATICA ESCRITA REVISADA (CAS, sem Lean) — registradas no diario e no Atlas como
 10040  --   [DERIVED], nao como flags; a propria bancada: "nao promover demonstracoes escritas a flags de compilacao".
 10041  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (98 -> 93 -> 83 -> 77...),
 10042  --   77 ja no kernel pulados; 21/21 hashes lidos dos bytes; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 10043  --   21/21 contra o kernel v338, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 10044  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 10045  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 10046  -- ---------------------------------------------------------------------
 10047  import TGLExt.FiniteCommutatorEvolution
 10048  import Mathlib.Analysis.Normed.Group.Tannery
 10049  import Mathlib.Analysis.SpecificLimits.Normed
 10050  import Mathlib.Data.Nat.Factorial.BigOperators
 10051  import Mathlib.Data.Nat.Choose.Basic
 10052  
 10053  set_option autoImplicit false
 10054  set_option maxHeartbeats 1200000
 10055  set_option synthInstance.maxHeartbeats 200000
 10056  namespace ChatgptAudit.SmallTimeLocalLimit
 10057  open TGLExt Filter Topology ChatgptAudit.BondLocality ChatgptAudit.FiniteCommutatorSeries
 10058  noncomputable section
 10059  open scoped Nat
 10060  
 10061  def commutatorSeriesTerm {P : SiteProfile} (D : BondInteractionData P)
 10062      (N : ℕ) (A : BondOperator P) (t : ℝ) (k : ℕ) : BondOperator P :=
 10063    (((t : ℂ) * Complex.I) ^ k / (k.factorial : ℂ)) • iteratedCutoffBracket D N A k
 10064  
 10065  def localSeriesMajorant (J : ℝ) (R : ℕ) (a t : ℝ) (k : ℕ) : ℝ :=
 10066    (2 * J * |t|) ^ k * ((k + R).choose R : ℝ) * a
 10067  
 10068  theorem growth_product_factorial_choose (R k : ℕ) :
 10069      (∏ r ∈ Finset.range k, ((R + r + 1 : ℕ) : ℝ)) =
 10070        (k.factorial : ℝ) * ((R + k).choose k : ℝ) := by
 10071    have hn : (∏ r ∈ Finset.range k, (R + r + 1)) =
 10072        k.factorial * (R + k).choose k := by
 10073      rw [← Nat.ascFactorial_eq_factorial_mul_choose]
 10074      simp only [Nat.ascFactorial_eq_prod_range, Nat.add_right_comm]
 10075    exact_mod_cast hn
 10076  
 10077  theorem growth_factorial_quotient (J t : ℝ) (R k : ℕ) :
 10078      (|t| ^ k / (k.factorial : ℝ)) * commutatorGrowth J R k =
 10079        (2 * J * |t|) ^ k * ((k + R).choose R : ℝ) := by
 10080    have hk : (k.factorial : ℝ) ≠ 0 := by exact_mod_cast k.factorial_ne_zero
 10081    have hc : (R + k).choose k = (k + R).choose R := by
 10082      rw [Nat.add_comm R k]
 10083      exact Nat.choose_symm_add
 10084    rw [commutatorGrowth,growth_product_factorial_choose,hc]
 10085    rw [mul_pow]
 10086    field_simp
 10087    ring
 10088  
 10089  theorem commutator_series_term_norm {P : SiteProfile} (D : BondInteractionData P)
 10090      (N : ℕ) (A : BondOperator P) (t : ℝ) (k : ℕ) :
 10091      ‖commutatorSeriesTerm D N A t k‖ =
 10092        (|t| ^ k / (k.factorial : ℝ)) * ‖iteratedCutoffBracket D N A k‖ := by
 10093    simp [commutatorSeriesTerm,norm_smul,norm_pow]
 10094  
 10095  theorem commutator_series_uniform_bound {P : SiteProfile} (D : BondInteractionData P)
 10096      {A : BondOperator P} {R : ℕ}
 10097      (hA : A ∈ chainLocalAlgebra P (Set.Iic R)) (N : ℕ) (t : ℝ) (k : ℕ) :
 10098      ‖commutatorSeriesTerm D N A t k‖ ≤ localSeriesMajorant D.bound R ‖A‖ t k := by
 10099    rw [commutator_series_term_norm]
 10100    calc
 10101      (|t| ^ k / (k.factorial : ℝ)) * ‖iteratedCutoffBracket D N A k‖
 10102          ≤ (|t| ^ k / (k.factorial : ℝ)) *
 10103              (commutatorGrowth D.bound R k * ‖A‖) :=
 10104        mul_le_mul_of_nonneg_left (iterated_bracket_uniform_bound D hA N k) (by positivity)
 10105      _ = localSeriesMajorant D.bound R ‖A‖ t k := by
 10106        rw [← mul_assoc,growth_factorial_quotient]
 10107        rfl
 10108  
 10109  theorem local_series_majorant_summable (J : ℝ) (R : ℕ) (a t : ℝ)
 10110      (hJ : 0 ≤ J) (ht : 2 * J * |t| < 1) :
 10111      Summable (localSeriesMajorant J R a t) := by
 10112    have hq : ‖2 * J * |t|‖ < 1 := by
 10113      rw [Real.norm_eq_abs,abs_of_nonneg (by positivity)]
 10114      exact ht
 10115    have hs := (summable_choose_mul_geometric_of_norm_lt_one R hq).mul_right a
 10116    apply hs.congr
 10117    intro k
 10118    dsimp [localSeriesMajorant]
 10119    ring
 10120  
 10121  def stabilizedSeriesTerm {P : SiteProfile} (D : BondInteractionData P)
 10122      (R : ℕ) (A : BondOperator P) (t : ℝ) (k : ℕ) : BondOperator P :=
 10123    commutatorSeriesTerm D (R + k) A t k
 10124  
 10125  theorem commutator_series_term_stabilizes {P : SiteProfile} (D : BondInteractionData P)
 10126      {A : BondOperator P} {R : ℕ}
 10127      (hA : A ∈ chainLocalAlgebra P (Set.Iic R)) (t : ℝ) (k N : ℕ)
 10128      (hN : R + k ≤ N) :
 10129      commutatorSeriesTerm D N A t k = stabilizedSeriesTerm D R A t k := by
 10130    unfold commutatorSeriesTerm stabilizedSeriesTerm
 10131    rw [iterated_bracket_cutoff_independent D hA k N (R + k) hN le_rfl]
 10132    rfl
 10133  
 10134  theorem commutator_series_term_tendsto {P : SiteProfile} (D : BondInteractionData P)
 10135      {A : BondOperator P} {R : ℕ}
 10136      (hA : A ∈ chainLocalAlgebra P (Set.Iic R)) (t : ℝ) (k : ℕ) :
 10137      Tendsto (fun N => commutatorSeriesTerm D N A t k) atTop
 10138        (𝓝 (stabilizedSeriesTerm D R A t k)) := by
 10139    apply tendsto_const_nhds.congr'
 10140    filter_upwards [eventually_ge_atTop (R + k)] with N hN
 10141    exact (commutator_series_term_stabilizes D hA t k N hN).symm
 10142  
 10143  theorem stabilized_series_summable {P : SiteProfile} (D : BondInteractionData P)
 10144      {A : BondOperator P} {R : ℕ}
 10145      (hA : A ∈ chainLocalAlgebra P (Set.Iic R)) (t : ℝ)
 10146      (ht : 2 * D.bound * |t| < 1) :
 10147      Summable (stabilizedSeriesTerm D R A t) := by
 10148    exact (local_series_majorant_summable D.bound R ‖A‖ t D.bound_nonnegative ht).of_norm_bounded
 10149      (fun k => commutator_series_uniform_bound D hA (R + k) t k)
 10150  
 10151  def localSeriesEvolution {P : SiteProfile} (D : BondInteractionData P)
 10152      (R : ℕ) (t : ℝ) (A : BondOperator P) : BondOperator P :=
 10153    ∑' k, stabilizedSeriesTerm D R A t k
 10154  
 10155  theorem finite_evolution_tendsto_local_series {P : SiteProfile} (D : BondInteractionData P)
 10156      {A : BondOperator P} {R : ℕ}
 10157      (hA : A ∈ chainLocalAlgebra P (Set.Iic R)) (t : ℝ)
 10158      (ht : 2 * D.bound * |t| < 1) :
 10159      Tendsto (fun N => finiteEvolution D N t A) atTop
 10160        (𝓝 (localSeriesEvolution D R t A)) := by
 10161    have hl := tendsto_tsum_of_dominated_convergence
 10162      (local_series_majorant_summable D.bound R ‖A‖ t D.bound_nonnegative ht)
 10163      (commutator_series_term_tendsto D hA t)
 10164      (Eventually.of_forall (fun N k => commutator_series_uniform_bound D hA N t k))
 10165    simpa only [localSeriesEvolution,commutatorSeriesTerm,← finite_evolution_eq_tsum] using hl
 10166  
 10167  theorem finite_evolution_cauchy_local {P : SiteProfile} (D : BondInteractionData P)
 10168      {A : BondOperator P} {R : ℕ}
 10169      (hA : A ∈ chainLocalAlgebra P (Set.Iic R)) (t : ℝ)
 10170      (ht : 2 * D.bound * |t| < 1) :
 10171      CauchySeq (fun N => finiteEvolution D N t A) :=
 10172    (finite_evolution_tendsto_local_series D hA t ht).cauchySeq
 10173  
 10174  theorem local_series_evolution_norm {P : SiteProfile} (D : BondInteractionData P)
 10175      {A : BondOperator P} {R : ℕ}
 10176      (hA : A ∈ chainLocalAlgebra P (Set.Iic R)) (t : ℝ)
 10177      (ht : 2 * D.bound * |t| < 1) :
 10178      ‖localSeriesEvolution D R t A‖ = ‖A‖ := by
 10179    have hn := (finite_evolution_tendsto_local_series D hA t ht).norm
 10180    simp only [finite_evolution_isometry] at hn
 10181    exact tendsto_nhds_unique hn tendsto_const_nhds
 10182  
 10183  theorem local_series_evolution_independent_prefix {P : SiteProfile} (D : BondInteractionData P)
 10184      {A : BondOperator P} {R S : ℕ}
 10185      (hR : A ∈ chainLocalAlgebra P (Set.Iic R))
 10186      (hS : A ∈ chainLocalAlgebra P (Set.Iic S)) (t : ℝ)
 10187      (ht : 2 * D.bound * |t| < 1) :
 10188      localSeriesEvolution D R t A = localSeriesEvolution D S t A :=
 10189    tendsto_nhds_unique (finite_evolution_tendsto_local_series D hR t ht)
 10190      (finite_evolution_tendsto_local_series D hS t ht)
 10191  
 10192  #print axioms commutatorSeriesTerm
 10193  #print axioms localSeriesMajorant
 10194  #print axioms growth_product_factorial_choose
 10195  #print axioms growth_factorial_quotient
 10196  #print axioms commutator_series_term_norm
 10197  #print axioms commutator_series_uniform_bound
 10198  #print axioms local_series_majorant_summable
 10199  #print axioms stabilizedSeriesTerm
 10200  #print axioms commutator_series_term_stabilizes
 10201  #print axioms commutator_series_term_tendsto
 10202  #print axioms stabilized_series_summable
 10203  #print axioms localSeriesEvolution
 10204  #print axioms finite_evolution_tendsto_local_series
 10205  #print axioms finite_evolution_cauchy_local
 10206  #print axioms local_series_evolution_norm
 10207  #print axioms local_series_evolution_independent_prefix
 10208  end
 10209  end ChatgptAudit.SmallTimeLocalLimit
 10210  ''',
 10211      "TGLExt/MixedGibbsGravitationalBridge.lean":
 10212  r'''-- ---------------------------------------------------------------------
 10213  -- PEDRA DA BANCADA CHATGPT — LOTE 063..066 (09/09/2026, noite), transposta em 10/09/2026 (ENTREGA_067 = elo do lote)
 10214  -- Os 21 modulos restantes da bancada (elos 83 -> 93 -> 98 da cadeia de copias integradas; 77 ja na v338).
 10215  --   063 (6 modulos, 113 teoremas): RESPOSTA GIBBS ANTES DA FONTE — protocolo misto (W = X + Z, medicao Z, s = v^2 t^2):
 10216  --     igualdade das respostas de entropia e energia de referencia na ordem quadratica; a fonte calculada da resposta com
 10217  --     conservacao por closed/wave; o seletor transporta o registro; O LIMITE LOCAL DE INTERACOES EXTENSIVAS (Lean);
 10218  --     a lei fisica de area e a metrica seguem entradas. [DERIVED, escrito]: Araki/GNS, tempo global, KMS no fecho C*.
 10219  --   065 (10 modulos, 108 teoremas): estabilidade do prefixo do caracter, resolucao finita, controle de malha do
 10220  --     registro, cotas de erro da resposta finita, precisao finita de Gibbs misto, janela de amostragem; METRICA DE
 10221  --     FISHER-LORENTZ SELECIONADA, variacao da densidade de materia escalar, ponte Fisher-Gibbs, CONSERVACAO sigma.
 10222  --   066 (5 modulos, 67 teoremas): sigma DOS MESMOS P (phi_j = sqrt(P_j/(1 - P_s))), resposta de Gibbs ASSINADA (dois
 10223  --     sinais com probabilidades positivas), esperanca negativa renormalizada, cobertura, reconstrucao por DEZ LIMITES
 10224  --     (SignedGibbsFiniteRecord); T e entrada; nao se identifica o observavel com stress de QFT.
 10225  --   Estatuto: [REAL] o compilado; [INPUT] a lei de area, a metrica, T, a acao/particao; [DERIVED + KNOWN] Araki, GNS,
 10226  --   KMS C*; [OPEN] correspondencia geral de selecao/materia/protocolo/area, realizacao interagente, anomalias, UV.
 10227  --   As ENTREGAS 067..087 sao MATEMATICA ESCRITA REVISADA (CAS, sem Lean) — registradas no diario e no Atlas como
 10228  --   [DERIVED], nao como flags; a propria bancada: "nao promover demonstracoes escritas a flags de compilacao".
 10229  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (98 -> 93 -> 83 -> 77...),
 10230  --   77 ja no kernel pulados; 21/21 hashes lidos dos bytes; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 10231  --   21/21 contra o kernel v338, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 10232  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 10233  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 10234  -- ---------------------------------------------------------------------
 10235  import TGLExt.MixedQuadraticGibbsResponse
 10236  import TGLExt.ProbeResponseRecord
 10237  import TGLExt.SelectorRecordReconstruction
 10238  
 10239  set_option autoImplicit false
 10240  set_option maxHeartbeats 1500000
 10241  namespace ChatgptAudit.MixedGibbsGravity
 10242  open Matrix Filter Topology Set TGLExt ChatgptAudit
 10243    ChatgptAudit.Coherent023 ChatgptAudit.FiniteCoherentSource
 10244    ChatgptAudit.GravitationalRecord ChatgptAudit.GeneralMetric
 10245    ChatgptAudit.GeneralClausius ChatgptAudit.AngularTensorCodec
 10246    ChatgptAudit.ProbeSource ChatgptAudit.MixedQuadraticGibbs
 10247    ChatgptAudit.Micro021 ChatgptAudit.SelectorRecord ChatgptAudit.SelectedAtlas
 10248    ChatgptAudit.UnifiedRecorded
 10249  open scoped ContDiff
 10250  noncomputable section
 10251  variable {J : Type} [Fintype J] {U : Set Coordinate4}
 10252  
 10253  /-- The positive response is derived from the fixed mixed Gibbs protocol, not from T. -/
 10254  def gibbsSlope (k : ℝ) : ℝ := Real.sqrt (2*k/Real.cosh k^2)
 10255  
 10256  /-- Sum of the entropies of finitely many independent, normalized two-outcome probes. -/
 10257  def gibbsEntropyIncrement (k : J → ℝ) (w : J → Coordinate4) (d : Coordinate4) (t : ℝ) : ℝ :=
 10258    ∑ j, (finiteEntropy (quadraticWeights (k j) (covectorRead (w j) d) t)-finiteEntropy (mixedBase (k j)))
 10259  
 10260  def gibbsModularIncrement (k : J → ℝ) (w : J → Coordinate4) (d : Coordinate4) (t : ℝ) : ℝ :=
 10261    ∑ j, modularIncrement (mixedBase (k j)) (quadraticWeights (k j) (covectorRead (w j) d) t)
 10262  
 10263  def gibbsRecord (metric : LorentzProbabilityRecord U) (k : J → ℝ)
 10264      (w : J → CovectorField4) (hw : ∀ j, SmoothVectorOn U (w j)) :
 10265      GravitationalResponseRecord U :=
 10266    probeRecord metric (fun j => gibbsSlope (k j)) w hw
 10267  
 10268  theorem gibbs_slope_sq (k : ℝ) (hk : 0 < k) : gibbsSlope k^2=2*k/Real.cosh k^2 := by
 10269    apply Real.sq_sqrt
 10270    positivity
 10271  
 10272  theorem gibbs_slope_positive (k : ℝ) (hk : 0 < k) : 0 < gibbsSlope k := by
 10273    unfold gibbsSlope
 10274    positivity
 10275  
 10276  theorem gibbs_coupling (k : ℝ) (hk : 0 < k) :
 10277      responseCoupling (gibbsSlope k)=k/(Real.pi*Real.cosh k^2) := by
 10278    rw [responseCoupling,gibbs_slope_sq k hk]
 10279    ring
 10280  
 10281  theorem gibbs_response_coefficient (k velocity : ℝ) (hk : 0 < k) :
 10282      -(gibbsSlope k*velocity)^2/2 = -k/Real.cosh k^2*velocity^2 := by
 10283    rw [mul_pow,gibbs_slope_sq k hk]
 10284    ring
 10285  
 10286  theorem gibbs_entropy_response_limit (k : J → ℝ) (hk : ∀ j, 0 < k j)
 10287      (w : J → Coordinate4) (d : Coordinate4) :
 10288      Tendsto (fun t => gibbsEntropyIncrement k w d t/t^2) (𝓝[<] (0 : ℝ))
 10289        (𝓝 (probeEntropyResponse (fun j => gibbsSlope (k j)) w d)) := by
 10290    have h := tendsto_finsetSum Finset.univ (fun j _ =>
 10291      quadratic_entropy_limit (hk j) (covectorRead (w j) d))
 10292    simpa only [gibbsEntropyIncrement,Finset.sum_div,probeEntropyResponse,
 10293      gibbs_response_coefficient _ _ (hk _)] using h
 10294  
 10295  theorem gibbs_modular_response_limit (k : J → ℝ) (hk : ∀ j, 0 < k j)
 10296      (w : J → Coordinate4) (d : Coordinate4) :
 10297      Tendsto (fun t => gibbsModularIncrement k w d t/t^2) (𝓝[<] (0 : ℝ))
 10298        (𝓝 (probeEntropyResponse (fun j => gibbsSlope (k j)) w d)) := by
 10299    have h := tendsto_finsetSum Finset.univ (fun j _ =>
 10300      quadratic_modular_increment_limit (hk j) (covectorRead (w j) d))
 10301    simpa only [gibbsModularIncrement,Finset.sum_div,probeEntropyResponse,
 10302      gibbs_response_coefficient _ _ (hk _)] using h
 10303  
 10304  theorem gibbs_entropy_modular_difference (k : J → ℝ) (hk : ∀ j, 0 < k j)
 10305      (w : J → Coordinate4) (d : Coordinate4) :
 10306      Tendsto (fun t => (gibbsEntropyIncrement k w d t-gibbsModularIncrement k w d t)/t^2)
 10307        (𝓝[<] (0 : ℝ)) (𝓝 0) := by
 10308    simpa only [sub_self,←sub_div] using
 10309      (gibbs_entropy_response_limit k hk w d).sub (gibbs_modular_response_limit k hk w d)
 10310  
 10311  theorem gibbs_record_metric (metric : LorentzProbabilityRecord U) (k : J → ℝ)
 10312      (w : J → CovectorField4) (hw : ∀ j, SmoothVectorOn U (w j)) :
 10313      recordMetric (gibbsRecord metric k w hw)=decodeRecord metric.data := rfl
 10314  
 10315  theorem gibbs_record_source (metric : LorentzProbabilityRecord U) (k : J → ℝ)
 10316      (hk : ∀ j, 0 < k j) (w : J → CovectorField4) (hw : ∀ j, SmoothVectorOn U (w j)) :
 10317      recordSource (gibbsRecord metric k w hw)=
 10318        finiteCovectorStressField (decodeRecord metric.data) (metricInverse (decodeRecord metric.data))
 10319          w (fun _ => 1) (fun j => k j/(Real.pi*Real.cosh (k j)^2)) := by
 10320    rw [gibbsRecord,probe_record_source]
 10321    simp only [gibbs_coupling _ (hk _)]
 10322  
 10323  theorem gibbs_entropy_null_limit (metric : LorentzProbabilityRecord U) (k : J → ℝ)
 10324      (hk : ∀ j, 0 < k j) (w : J → CovectorField4) (hw : ∀ j, SmoothVectorOn U (w j))
 10325      (x d : Coordinate4) (hn : tensorQuad (recordMetric (gibbsRecord metric k w hw) x) d=0) :
 10326      Tendsto (fun t => gibbsEntropyIncrement k (fun j => w j x) d t/t^2)
 10327        (𝓝[<] (0 : ℝ)) (𝓝 (-Real.pi*tensorQuad (recordSource (gibbsRecord metric k w hw) x) d)) := by
 10328    have h := gibbs_entropy_response_limit k hk (fun j => w j x) d
 10329    rw [probe_record_null_response metric (fun j => gibbsSlope (k j)) w hw x d hn] at h
 10330    exact h
 10331  
 10332  theorem gibbs_modular_null_limit (metric : LorentzProbabilityRecord U) (k : J → ℝ)
 10333      (hk : ∀ j, 0 < k j) (w : J → CovectorField4) (hw : ∀ j, SmoothVectorOn U (w j))
 10334      (x d : Coordinate4) (hn : tensorQuad (recordMetric (gibbsRecord metric k w hw) x) d=0) :
 10335      Tendsto (fun t => gibbsModularIncrement k (fun j => w j x) d t/t^2)
 10336        (𝓝[<] (0 : ℝ)) (𝓝 (-Real.pi*tensorQuad (recordSource (gibbsRecord metric k w hw) x) d)) := by
 10337    have h := gibbs_modular_response_limit k hk (fun j => w j x) d
 10338    rw [probe_record_null_response metric (fun j => gibbsSlope (k j)) w hw x d hn] at h
 10339    exact h
 10340  
 10341  /-- Transfer of area matching uses equality of response coefficients, not equality of states. -/
 10342  theorem gibbs_area_transfers_to_record (metric : LorentzProbabilityRecord U) (k : J → ℝ)
 10343      (hk : ∀ j, 0 < k j) (w : J → CovectorField4) (hw : ∀ j, SmoothVectorOn U (w j))
 10344      (x d : Coordinate4) (hx : x∈U)
 10345      (hn : tensorQuad (recordMetric (gibbsRecord metric k w hw) x) d=0)
 10346      (eta : ℝ) (area : ℝ → ℝ)
 10347      (ha : Tendsto (fun t => (gibbsEntropyIncrement k (fun j => w j x) d t-
 10348        eta*(area t-area 0))/t^2) (𝓝[<] (0 : ℝ)) (𝓝 0)) :
 10349      Tendsto (fun t => microscopicAreaError (recordPreparation (gibbsRecord metric k w hw) x d)
 10350        eta area t/t^2) (𝓝[<] (0 : ℝ)) (𝓝 0) := by
 10351    have h := ((record_preparation_entropy_null (gibbsRecord metric k w hw) x d hx hn).sub
 10352      (gibbs_entropy_null_limit metric k hk w hw x d hn)).add ha
 10353    simp only [sub_self,zero_add] at h
 10354    convert! h using 1
 10355    funext t
 10356    unfold microscopicAreaError
 10357    ring
 10358  
 10359  /-- The physical area correspondence remains an explicit hypothesis. Conservation is paid
 10360  by the closed and wave equations of the probe covectors; no source tensor is an input. -/
 10361  theorem gibbs_einstein_from_observed_area
 10362      (hU : IsOpen U) (hconn : IsPreconnected U)
 10363      (metric : LorentzProbabilityRecord U) (k : J → ℝ) (hk : ∀ j, 0 < k j)
 10364      (w : J → CovectorField4) (hw : ∀ j, SmoothVectorOn U (w j))
 10365      (hc : ∀ j, ClosedCovectorOn U (w j))
 10366      (hwave : ∀ j, CovectorWaveOn U (metricInverse (decodeRecord metric.data))
 10367        (leviCivitaField (decodeRecord metric.data) (metricInverse (decodeRecord metric.data))) (w j))
 10368      (screens : MetricScreenFamily U (recordMetric (gibbsRecord metric k w hw)))
 10369      (eta : ℝ) (heta : eta≠0)
 10370      (harea : ∀ x (hx : x∈U) d (hv : d≠0)
 10371        (hn : tensorQuad (recordMetric (gibbsRecord metric k w hw) x) d=0),
 10372        Tendsto (fun t => (gibbsEntropyIncrement k (fun j => w j x) d t-eta*
 10373          (inducedArea (recordMetric (gibbsRecord metric k w hw)) (screens x hx d hv hn).curve
 10374            (screens x hx d hv hn).screen.vectors t-
 10375           inducedArea (recordMetric (gibbsRecord metric k w hw)) (screens x hx d hv hn).curve
 10376            (screens x hx d hv hn).screen.vectors 0))/t^2) (𝓝[<] (0 : ℝ)) (𝓝 0)) :
 10377      ∃ cosmological : ℝ, ∀ x∈U,
 10378        geometricEinsteinTensor (recordMetric (gibbsRecord metric k w hw))
 10379          (metricInverse (recordMetric (gibbsRecord metric k w hw)))
 10380          (leviCivitaField (recordMetric (gibbsRecord metric k w hw))
 10381            (metricInverse (recordMetric (gibbsRecord metric k w hw)))) x +
 10382          cosmological • recordMetric (gibbsRecord metric k w hw) x =
 10383            (2*Real.pi/eta) • recordSource (gibbsRecord metric k w hw) x := by
 10384    apply record_einstein_from_area U hU hconn (gibbsRecord metric k w hw) screens eta heta
 10385    · exact probe_record_conserved hU metric (fun j => gibbsSlope (k j)) w hw hc hwave
 10386    · intro x hx d hv hn
 10387      exact gibbs_area_transfers_to_record metric k hk w hw x d hx hn eta _ (harea x hx d hv hn)
 10388  
 10389  theorem gibbs_selector_recovers_fields [Nonempty U] (parameter : ℝ) (hp : parameter≠0)
 10390      (metric : LorentzProbabilityRecord U) (k : J → ℝ)
 10391      (w : J → CovectorField4) (hw : ∀ j, SmoothVectorOn U (w j)) :
 10392      let R := gibbsRecord metric k w hw
 10393      let D := reconstructedRecord (operatorCharacter parameter R)
 10394      EqOn (recordMetric D) (recordMetric R) U ∧ EqOn (recordSource D) (recordSource R) U :=
 10395    selector_reconstructs_metric_and_source parameter hp (gibbsRecord metric k w hw)
 10396  
 10397  theorem gibbs_selector_einstein_from_observed_area [Nonempty U]
 10398      (parameter : ℝ) (hp : parameter≠0) (hU : IsOpen U) (hconn : IsPreconnected U)
 10399      (metric : LorentzProbabilityRecord U) (k : J → ℝ) (hk : ∀ j, 0 < k j)
 10400      (w : J → CovectorField4) (hw : ∀ j, SmoothVectorOn U (w j))
 10401      (hc : ∀ j, ClosedCovectorOn U (w j))
 10402      (hwave : ∀ j, CovectorWaveOn U (metricInverse (decodeRecord metric.data))
 10403        (leviCivitaField (decodeRecord metric.data) (metricInverse (decodeRecord metric.data))) (w j))
 10404      (screens : MetricScreenFamily U (recordMetric (gibbsRecord metric k w hw)))
 10405      (eta : ℝ) (heta : eta≠0)
 10406      (harea : ∀ x (hx : x∈U) d (hv : d≠0)
 10407        (hn : tensorQuad (recordMetric (gibbsRecord metric k w hw) x) d=0),
 10408        Tendsto (fun t => (gibbsEntropyIncrement k (fun j => w j x) d t-eta*
 10409          (inducedArea (recordMetric (gibbsRecord metric k w hw)) (screens x hx d hv hn).curve
 10410            (screens x hx d hv hn).screen.vectors t-
 10411           inducedArea (recordMetric (gibbsRecord metric k w hw)) (screens x hx d hv hn).curve
 10412            (screens x hx d hv hn).screen.vectors 0))/t^2) (𝓝[<] (0 : ℝ)) (𝓝 0)) :
 10413      let D := reconstructedRecord (operatorCharacter parameter (gibbsRecord metric k w hw))
 10414      ∃ cosmological : ℝ, ∀ x∈U,
 10415        geometricEinsteinTensor (recordMetric D) (metricInverse (recordMetric D))
 10416          (leviCivitaField (recordMetric D) (metricInverse (recordMetric D))) x +
 10417          cosmological • recordMetric D x=(2*Real.pi/eta) • recordSource D x := by
 10418    apply selector_reconstructs_einstein_from_area parameter hp hU hconn
 10419      (gibbsRecord metric k w hw) screens eta heta
 10420    · exact probe_record_conserved hU metric (fun j => gibbsSlope (k j)) w hw hc hwave
 10421    · intro x hx d hv hn
 10422      apply (unified_area_matching_iff (gibbsRecord metric k w hw) x d eta _).mpr
 10423      exact gibbs_area_transfers_to_record metric k hk w hw x d hx hn eta _ (harea x hx d hv hn)
 10424  
 10425  #print axioms gibbsSlope
 10426  #print axioms gibbsEntropyIncrement
 10427  #print axioms gibbsModularIncrement
 10428  #print axioms gibbsRecord
 10429  #print axioms gibbs_slope_sq
 10430  #print axioms gibbs_slope_positive
 10431  #print axioms gibbs_coupling
 10432  #print axioms gibbs_response_coefficient
 10433  #print axioms gibbs_entropy_response_limit
 10434  #print axioms gibbs_modular_response_limit
 10435  #print axioms gibbs_entropy_modular_difference
 10436  #print axioms gibbs_record_metric
 10437  #print axioms gibbs_record_source
 10438  #print axioms gibbs_entropy_null_limit
 10439  #print axioms gibbs_modular_null_limit
 10440  #print axioms gibbs_area_transfers_to_record
 10441  #print axioms gibbs_einstein_from_observed_area
 10442  #print axioms gibbs_selector_recovers_fields
 10443  #print axioms gibbs_selector_einstein_from_observed_area
 10444  end
 10445  end ChatgptAudit.MixedGibbsGravity
 10446  ''',
 10447      "TGLExt/CharacterPrefixStability.lean":
 10448  r'''-- ---------------------------------------------------------------------
 10449  -- PEDRA DA BANCADA CHATGPT — LOTE 063..066 (09/09/2026, noite), transposta em 10/09/2026 (ENTREGA_067 = elo do lote)
 10450  -- Os 21 modulos restantes da bancada (elos 83 -> 93 -> 98 da cadeia de copias integradas; 77 ja na v338).
 10451  --   063 (6 modulos, 113 teoremas): RESPOSTA GIBBS ANTES DA FONTE — protocolo misto (W = X + Z, medicao Z, s = v^2 t^2):
 10452  --     igualdade das respostas de entropia e energia de referencia na ordem quadratica; a fonte calculada da resposta com
 10453  --     conservacao por closed/wave; o seletor transporta o registro; O LIMITE LOCAL DE INTERACOES EXTENSIVAS (Lean);
 10454  --     a lei fisica de area e a metrica seguem entradas. [DERIVED, escrito]: Araki/GNS, tempo global, KMS no fecho C*.
 10455  --   065 (10 modulos, 108 teoremas): estabilidade do prefixo do caracter, resolucao finita, controle de malha do
 10456  --     registro, cotas de erro da resposta finita, precisao finita de Gibbs misto, janela de amostragem; METRICA DE
 10457  --     FISHER-LORENTZ SELECIONADA, variacao da densidade de materia escalar, ponte Fisher-Gibbs, CONSERVACAO sigma.
 10458  --   066 (5 modulos, 67 teoremas): sigma DOS MESMOS P (phi_j = sqrt(P_j/(1 - P_s))), resposta de Gibbs ASSINADA (dois
 10459  --     sinais com probabilidades positivas), esperanca negativa renormalizada, cobertura, reconstrucao por DEZ LIMITES
 10460  --     (SignedGibbsFiniteRecord); T e entrada; nao se identifica o observavel com stress de QFT.
 10461  --   Estatuto: [REAL] o compilado; [INPUT] a lei de area, a metrica, T, a acao/particao; [DERIVED + KNOWN] Araki, GNS,
 10462  --   KMS C*; [OPEN] correspondencia geral de selecao/materia/protocolo/area, realizacao interagente, anomalias, UV.
 10463  --   As ENTREGAS 067..087 sao MATEMATICA ESCRITA REVISADA (CAS, sem Lean) — registradas no diario e no Atlas como
 10464  --   [DERIVED], nao como flags; a propria bancada: "nao promover demonstracoes escritas a flags de compilacao".
 10465  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (98 -> 93 -> 83 -> 77...),
 10466  --   77 ja no kernel pulados; 21/21 hashes lidos dos bytes; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 10467  --   21/21 contra o kernel v338, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 10468  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 10469  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 10470  -- ---------------------------------------------------------------------
 10471  import TGLExt.SelectedGravitationalAtlas
 10472  import TGLExt.InfiniteCocycleDecoding
 10473  import TGLExt.GeometricLikelihoodSeparation
 10474  
 10475  set_option autoImplicit false
 10476  set_option maxHeartbeats 1200000
 10477  namespace ChatgptAudit.CharacterPrecision
 10478  open Filter Topology Set TGLExt ChatgptAudit.CocycleRealization
 10479    ChatgptAudit.Response028 ChatgptAudit.Cocycle030 ChatgptAudit.SelectedAtlas
 10480    ChatgptAudit.GravitationalRecord
 10481  noncomputable section
 10482  
 10483  /-- Agreement of the first N encoded bits. No field topology is implied. -/
 10484  def SamePrefix (u v : ℕ → Bool) (N : ℕ) : Prop := ∀ n, n < N → u n = v n
 10485  
 10486  /-- The strict gap between a digit and all subsequent digits. -/
 10487  def siteGap (t : ℝ) (n : ℕ) : ℝ :=
 10488    geometricContrast t n - ∑' k, geometricContrast t (n + 1 + k)
 10489  
 10490  /-- For N >= 1, the minimum of the first N digit gaps; N=0 uses the first gap. -/
 10491  def prefixGap (t : ℝ) : ℕ → ℝ
 10492    | 0 => siteGap t 0
 10493    | N + 1 => min (prefixGap t N) (siteGap t N)
 10494  
 10495  theorem site_gap_positive {t : ℝ} (ht : t ≠ 0) (n : ℕ) :
 10496      0 < siteGap t n := by
 10497    exact sub_pos.mpr (geometric_contrast_dominates_entire_tail ht n)
 10498  
 10499  theorem prefix_gap_positive {t : ℝ} (ht : t ≠ 0) (N : ℕ) :
 10500      0 < prefixGap t N := by
 10501    induction N with
 10502    | zero => exact site_gap_positive ht 0
 10503    | succ N ih => exact lt_min ih (site_gap_positive ht N)
 10504  
 10505  theorem prefix_gap_le_site_gap (t : ℝ) (N n : ℕ) (hn : n < N) :
 10506      prefixGap t N ≤ siteGap t n := by
 10507    induction N with
 10508    | zero => omega
 10509    | succ N ih =>
 10510        rcases Nat.lt_succ_iff_lt_or_eq.mp hn with hlt | rfl
 10511        · exact (min_le_left _ _).trans (ih hlt)
 10512        · exact min_le_right _ _
 10513  
 10514  theorem binary_code_split_before {a : ℕ → ℝ} (ha : ∀ n, 0 ≤ a n)
 10515      (hs : Summable a) (u : ℕ → Bool) (N : ℕ) :
 10516      binaryCode a u = (∑ n ∈ Finset.range N, digitTerm a u n) +
 10517        ∑' k, digitTerm a u (N + k) := by
 10518    have h := (digit_summable ha hs u).sum_add_tsum_nat_add N
 10519    simpa only [binaryCode, Nat.add_comm] using h.symm
 10520  
 10521  theorem binary_code_prefix_error {a : ℕ → ℝ} (ha : ∀ n, 0 ≤ a n)
 10522      (hs : Summable a) (u v : ℕ → Bool) (N : ℕ) (hp : SamePrefix u v N) :
 10523      |binaryCode a u - binaryCode a v| ≤ ∑' k, a (N + k) := by
 10524    have he : (∑ n ∈ Finset.range N, digitTerm a u n) =
 10525        ∑ n ∈ Finset.range N, digitTerm a v n := by
 10526      apply Finset.sum_congr rfl
 10527      intro n hn
 10528      simp only [digitTerm, hp n (Finset.mem_range.mp hn)]
 10529    have hsu : Summable (fun k => digitTerm a u (N + k)) :=
 10530      (digit_summable ha hs u).comp_injective (fun _ _ h => Nat.add_left_cancel h)
 10531    have hsv : Summable (fun k => digitTerm a v (N + k)) :=
 10532      (digit_summable ha hs v).comp_injective (fun _ _ h => Nat.add_left_cancel h)
 10533    have hsa : Summable (fun k => a (N + k)) :=
 10534      hs.comp_injective (fun _ _ h => Nat.add_left_cancel h)
 10535    have hu0 : 0 ≤ ∑' k, digitTerm a u (N + k) :=
 10536      tsum_nonneg (fun k => (digit_term_bounds ha u (N + k)).1)
 10537    have hv0 : 0 ≤ ∑' k, digitTerm a v (N + k) :=
 10538      tsum_nonneg (fun k => (digit_term_bounds ha v (N + k)).1)
 10539    have hua := Summable.tsum_le_tsum (fun k => (digit_term_bounds ha u (N + k)).2) hsu hsa
 10540    have hva := Summable.tsum_le_tsum (fun k => (digit_term_bounds ha v (N + k)).2) hsv hsa
 10541    rw [binary_code_split_before ha hs u N, binary_code_split_before ha hs v N, he]
 10542    exact abs_le.mpr ⟨by linarith, by linarith⟩
 10543  
 10544  theorem reading_difference_eq_code_difference (t : ℝ) (u v : ℕ → Bool) :
 10545      |geometricLogReading t u - geometricLogReading t v| =
 10546        |binaryCode (geometricContrast t) u - binaryCode (geometricContrast t) v| := by
 10547    unfold geometricLogReading
 10548    rw [show (∑' n, logOneRatio (geometricArgument t n)) - binaryCode (geometricContrast t) u -
 10549        ((∑' n, logOneRatio (geometricArgument t n)) - binaryCode (geometricContrast t) v) =
 10550        -(binaryCode (geometricContrast t) u - binaryCode (geometricContrast t) v) by ring]
 10551    exact abs_neg _
 10552  
 10553  theorem contrast_tail_explicit_bound (t : ℝ) (N : ℕ) :
 10554      (∑' k, geometricContrast t (N + k)) ≤ regularParameter t / 2 * (1 / 2 : ℝ) ^ N := by
 10555    have hpoint (k : ℕ) : geometricContrast t (N + k) ≤
 10556        (regularParameter t / 4 * (1 / 2 : ℝ) ^ N) * (1 / 2 : ℝ) ^ k := by
 10557      have h := contrast_upper (geometric_argument_bounds t (N + k)).1
 10558        (geometric_argument_bounds t (N + k)).2
 10559      change geometricContrast t (N + k) ≤
 10560        6 * ((1 / 24) * (1 / 2 : ℝ) ^ (N + k) * regularParameter t) at h
 10561      rw [pow_add] at h
 10562      convert h using 1
 10563      ring
 10564    have hsa : Summable (fun k => geometricContrast t (N + k)) :=
 10565      (geometric_contrast_summable t).comp_injective (fun _ _ h => Nat.add_left_cancel h)
 10566    have hsg : Summable (fun k => (regularParameter t / 4 * (1 / 2 : ℝ) ^ N) * (1 / 2 : ℝ) ^ k) :=
 10567      (summable_geometric_of_lt_one (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num)).mul_left _
 10568    calc
 10569      (∑' k, geometricContrast t (N + k)) ≤
 10570          ∑' k, (regularParameter t / 4 * (1 / 2 : ℝ) ^ N) * (1 / 2 : ℝ) ^ k :=
 10571        Summable.tsum_le_tsum hpoint hsa hsg
 10572      _ = regularParameter t / 2 * (1 / 2 : ℝ) ^ N := by
 10573        rw [tsum_mul_left, tsum_geometric_of_lt_one (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num)]
 10574        ring
 10575  
 10576  theorem geometric_reading_prefix_error_bound (t : ℝ) (u v : ℕ → Bool)
 10577      (N : ℕ) (hp : SamePrefix u v N) :
 10578      |geometricLogReading t u - geometricLogReading t v| ≤
 10579        regularParameter t / 2 * (1 / 2 : ℝ) ^ N := by
 10580    rw [reading_difference_eq_code_difference]
 10581    exact (binary_code_prefix_error (geometric_contrast_nonnegative t)
 10582      (geometric_contrast_summable t) u v N hp).trans (contrast_tail_explicit_bound t N)
 10583  
 10584  theorem oriented_first_difference_gap (t : ℝ) (u v : ℕ → Bool) (n : ℕ)
 10585      (hp : SamePrefix u v n) (hu : u n = false) (hv : v n = true) :
 10586      siteGap t n ≤ binaryCode (geometricContrast t) v - binaryCode (geometricContrast t) u := by
 10587    have he : (∑ k ∈ Finset.range n, digitTerm (geometricContrast t) u k) =
 10588        ∑ k ∈ Finset.range n, digitTerm (geometricContrast t) v k := by
 10589      apply Finset.sum_congr rfl
 10590      intro k hk
 10591      simp only [digitTerm, hp k (Finset.mem_range.mp hk)]
 10592    rw [code_prefix_tail (geometric_contrast_nonnegative t) (geometric_contrast_summable t) u n,
 10593      code_prefix_tail (geometric_contrast_nonnegative t) (geometric_contrast_summable t) v n, he]
 10594    have htu := (digit_tail_bounds (geometric_contrast_nonnegative t) (geometric_contrast_summable t) u n).2
 10595    have htv := (digit_tail_bounds (geometric_contrast_nonnegative t) (geometric_contrast_summable t) v n).1
 10596    have du : digitTerm (geometricContrast t) u n = 0 := by simp [digitTerm, hu]
 10597    have dv : digitTerm (geometricContrast t) v n = geometricContrast t n := by simp [digitTerm, hv]
 10598    rw [du, dv]
 10599    unfold siteGap
 10600    linarith
 10601  
 10602  theorem first_difference_reading_gap (t : ℝ) (u v : ℕ → Bool) (n : ℕ)
 10603      (hp : SamePrefix u v n) (hne : u n ≠ v n) :
 10604      siteGap t n ≤ |geometricLogReading t u - geometricLogReading t v| := by
 10605    rw [reading_difference_eq_code_difference]
 10606    cases hu : u n <;> cases hv : v n
 10607    · exact False.elim (hne (hu.trans hv.symm))
 10608    · have h := oriented_first_difference_gap t u v n hp hu hv
 10609      exact h.trans (by simpa only [abs_sub_comm] using
 10610        (le_abs_self (binaryCode (geometricContrast t) v - binaryCode (geometricContrast t) u)))
 10611    · have h := oriented_first_difference_gap t v u n (fun k hk => (hp k hk).symm) hv hu
 10612      exact h.trans (le_abs_self _)
 10613    · exact False.elim (hne (hu.trans hv.symm))
 10614  
 10615  theorem near_readings_have_same_prefix (t : ℝ) (u v : ℕ → Bool) (N : ℕ)
 10616      (hclose : |geometricLogReading t u - geometricLogReading t v| < prefixGap t N) :
 10617      SamePrefix u v N := by
 10618    by_contra hnot
 10619    have hex : ∃ n, n < N ∧ u n ≠ v n := by
 10620      unfold SamePrefix at hnot
 10621      push Not at hnot
 10622      exact hnot
 10623    let n := Nat.find hex
 10624    have hn : n < N ∧ u n ≠ v n := Nat.find_spec hex
 10625    have hp : SamePrefix u v n := by
 10626      intro k hk
 10627      by_contra hne
 10628      exact Nat.find_min hex hk ⟨lt_trans hk hn.1, hne⟩
 10629    have hgap := (prefix_gap_le_site_gap t N n hn.1).trans
 10630      (first_difference_reading_gap t u v n hp hn.2)
 10631    exact (not_lt_of_ge hgap) hclose
 10632  
 10633  theorem noisy_candidates_have_same_prefix (t z error : ℝ) (u v : ℕ → Bool) (N : ℕ)
 10634      (hu : |geometricLogReading t u - z| ≤ error)
 10635      (hv : |geometricLogReading t v - z| ≤ error)
 10636      (hresolution : 2 * error < prefixGap t N) : SamePrefix u v N := by
 10637    apply near_readings_have_same_prefix t u v N
 10638    have h := abs_sub_le (geometricLogReading t u) z (geometricLogReading t v)
 10639    rw [abs_sub_comm z] at h
 10640    linarith
 10641  
 10642  theorem record_character_prefix_error_bound {U : Set Coordinate4} [Nonempty U]
 10643      (t : ℝ) (R S : GravitationalResponseRecord U) (N : ℕ)
 10644      (hp : SamePrefix (recordBits R) (recordBits S) N) :
 10645      |recordCharacter t R - recordCharacter t S| ≤
 10646        regularParameter t / 2 * (1 / 2 : ℝ) ^ N :=
 10647    geometric_reading_prefix_error_bound t (recordBits R) (recordBits S) N hp
 10648  
 10649  theorem near_record_characters_have_same_prefix {U : Set Coordinate4} [Nonempty U]
 10650      (t : ℝ) (R S : GravitationalResponseRecord U) (N : ℕ)
 10651      (hclose : |recordCharacter t R - recordCharacter t S| < prefixGap t N) :
 10652      SamePrefix (recordBits R) (recordBits S) N :=
 10653    near_readings_have_same_prefix t (recordBits R) (recordBits S) N hclose
 10654  
 10655  theorem near_record_characters_same_rational_cut {U : Set Coordinate4} [Nonempty U]
 10656      (t : ℝ) (R S : GravitationalResponseRecord U) (N n : ℕ) (k : RecordComponent) (q : ℚ)
 10657      (hindex : Encodable.encode (n, k, q) < N)
 10658      (hclose : |recordCharacter t R - recordCharacter t S| < prefixGap t N) :
 10659      (recordValue R (TopologicalSpace.denseSeq U n) k < (q : ℝ) ↔
 10660        recordValue S (TopologicalSpace.denseSeq U n) k < (q : ℝ)) := by
 10661    have h := near_record_characters_have_same_prefix t R S N hclose _ hindex
 10662    simpa only [record_bit_at_probe, decide_eq_decide] using h
 10663  
 10664  #print axioms SamePrefix
 10665  #print axioms siteGap
 10666  #print axioms prefixGap
 10667  #print axioms site_gap_positive
 10668  #print axioms prefix_gap_positive
 10669  #print axioms prefix_gap_le_site_gap
 10670  #print axioms binary_code_split_before
 10671  #print axioms binary_code_prefix_error
 10672  #print axioms reading_difference_eq_code_difference
 10673  #print axioms contrast_tail_explicit_bound
 10674  #print axioms geometric_reading_prefix_error_bound
 10675  #print axioms oriented_first_difference_gap
 10676  #print axioms first_difference_reading_gap
 10677  #print axioms near_readings_have_same_prefix
 10678  #print axioms noisy_candidates_have_same_prefix
 10679  #print axioms record_character_prefix_error_bound
 10680  #print axioms near_record_characters_have_same_prefix
 10681  #print axioms near_record_characters_same_rational_cut
 10682  end
 10683  end ChatgptAudit.CharacterPrecision
 10684  ''',
 10685      "TGLExt/FiniteResponseErrorBounds.lean":
 10686  r'''-- ---------------------------------------------------------------------
 10687  -- PEDRA DA BANCADA CHATGPT — LOTE 063..066 (09/09/2026, noite), transposta em 10/09/2026 (ENTREGA_067 = elo do lote)
 10688  -- Os 21 modulos restantes da bancada (elos 83 -> 93 -> 98 da cadeia de copias integradas; 77 ja na v338).
 10689  --   063 (6 modulos, 113 teoremas): RESPOSTA GIBBS ANTES DA FONTE — protocolo misto (W = X + Z, medicao Z, s = v^2 t^2):
 10690  --     igualdade das respostas de entropia e energia de referencia na ordem quadratica; a fonte calculada da resposta com
 10691  --     conservacao por closed/wave; o seletor transporta o registro; O LIMITE LOCAL DE INTERACOES EXTENSIVAS (Lean);
 10692  --     a lei fisica de area e a metrica seguem entradas. [DERIVED, escrito]: Araki/GNS, tempo global, KMS no fecho C*.
 10693  --   065 (10 modulos, 108 teoremas): estabilidade do prefixo do caracter, resolucao finita, controle de malha do
 10694  --     registro, cotas de erro da resposta finita, precisao finita de Gibbs misto, janela de amostragem; METRICA DE
 10695  --     FISHER-LORENTZ SELECIONADA, variacao da densidade de materia escalar, ponte Fisher-Gibbs, CONSERVACAO sigma.
 10696  --   066 (5 modulos, 67 teoremas): sigma DOS MESMOS P (phi_j = sqrt(P_j/(1 - P_s))), resposta de Gibbs ASSINADA (dois
 10697  --     sinais com probabilidades positivas), esperanca negativa renormalizada, cobertura, reconstrucao por DEZ LIMITES
 10698  --     (SignedGibbsFiniteRecord); T e entrada; nao se identifica o observavel com stress de QFT.
 10699  --   Estatuto: [REAL] o compilado; [INPUT] a lei de area, a metrica, T, a acao/particao; [DERIVED + KNOWN] Araki, GNS,
 10700  --   KMS C*; [OPEN] correspondencia geral de selecao/materia/protocolo/area, realizacao interagente, anomalias, UV.
 10701  --   As ENTREGAS 067..087 sao MATEMATICA ESCRITA REVISADA (CAS, sem Lean) — registradas no diario e no Atlas como
 10702  --   [DERIVED], nao como flags; a propria bancada: "nao promover demonstracoes escritas a flags de compilacao".
 10703  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (98 -> 93 -> 83 -> 77...),
 10704  --   77 ja no kernel pulados; 21/21 hashes lidos dos bytes; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 10705  --   21/21 contra o kernel v338, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 10706  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 10707  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 10708  -- ---------------------------------------------------------------------
 10709  import TGLExt.GeneralSourceResponseReconstruction
 10710  import TGLExt.MixedGibbsGravitationalBridge
 10711  
 10712  set_option autoImplicit false
 10713  set_option maxHeartbeats 1800000
 10714  namespace ChatgptAudit.ResponseError
 10715  open Matrix TGLExt ChatgptAudit ChatgptAudit.FiniteResponseRecord
 10716    ChatgptAudit.FullSourceResponse ChatgptAudit.SignedCoverage
 10717    ChatgptAudit.GravitationalRecord ChatgptAudit.MixedGibbsGravity
 10718  noncomputable section
 10719  
 10720  def SampleErrorBound (delta : ℝ) (s r : ResponseSamples) : Prop :=
 10721    ∀ i, |s i-r i| ≤ delta
 10722  
 10723  def TensorErrorBound (delta : ℝ) (A B : Tensor4) : Prop :=
 10724    ∀ i j, |A i j-B i j| ≤ delta
 10725  
 10726  theorem three_term_error {a b c x y z delta : ℝ}
 10727      (ha : |a-x|≤delta) (hb : |b-y|≤delta) (hc : |c-z|≤delta) :
 10728      |(a-b-c)/2-(x-y-z)/2|≤3*delta/2 := by
 10729    obtain ⟨ha0,ha1⟩ := abs_le.mp ha
 10730    obtain ⟨hb0,hb1⟩ := abs_le.mp hb
 10731    obtain ⟨hc0,hc1⟩ := abs_le.mp hc
 10732    apply abs_le.mpr
 10733    constructor <;> linarith
 10734  
 10735  theorem decoded_response_error {delta : ℝ} (hd : 0≤delta) (s r : ResponseSamples)
 10736      (hs : SampleErrorBound delta s r) :
 10737      TensorErrorBound (3*delta/2) (decodeResponse s) (decodeResponse r) := by
 10738    have hdiag (i : Fin 10) : |s i-r i|≤3*delta/2 := (hs i).trans (by linarith)
 10739    have hpair (a b c : Fin 10) :
 10740        |(s a-s b-s c)/2-(r a-r b-r c)/2|≤3*delta/2 :=
 10741      three_term_error (hs a) (hs b) (hs c)
 10742    intro i j
 10743    fin_cases i <;> fin_cases j <;>
 10744      simp only [decodeResponse]
 10745    all_goals first | exact hdiag _ | exact hpair _ _ _
 10746  
 10747  theorem normalized_samples_error {delta : ℝ} (s r : ResponseSamples)
 10748      (hs : SampleErrorBound delta s r) :
 10749      SampleErrorBound (delta/Real.pi) (normalizedSamples s) (normalizedSamples r) := by
 10750    intro i
 10751    simp only [normalizedSamples,←sub_div,abs_div,abs_neg,abs_of_pos Real.pi_pos]
 10752    exact div_le_div_of_nonneg_right (hs i) Real.pi_pos.le
 10753  
 10754  theorem trace_product_error {B epsilon : ℝ} (hB : 0≤B)
 10755      (gi A C : Tensor4) (hgi : ∀ i j, |gi i j|≤B)
 10756      (hAC : TensorErrorBound epsilon A C) :
 10757      |Matrix.trace (gi*A)-Matrix.trace (gi*C)|≤16*B*epsilon := by
 10758    rw [←Matrix.trace_sub,←Matrix.mul_sub]
 10759    simp only [Matrix.trace,Matrix.diag,Matrix.mul_apply]
 10760    calc
 10761      |∑ i : Fin 4, ∑ j : Fin 4, gi i j*(A-C) j i|
 10762          ≤ ∑ i : Fin 4, ∑ j : Fin 4, |gi i j*(A-C) j i| :=
 10763        (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum (fun i _ =>
 10764          Finset.abs_sum_le_sum_abs _ _))
 10765      _ ≤ ∑ _i : Fin 4, ∑ _j : Fin 4, B*epsilon := by
 10766        apply Finset.sum_le_sum
 10767        intro i _
 10768        apply Finset.sum_le_sum
 10769        intro j _
 10770        rw [abs_mul]
 10771        exact mul_le_mul (hgi i j) (hAC j i) (abs_nonneg _) hB
 10772      _ = 16*B*epsilon := by simp; ring
 10773  
 10774  theorem trace_reverse_error {B G epsilon : ℝ} (hB : 0≤B)
 10775      (g gi A C : Tensor4) (hg : ∀ i j, |g i j|≤G) (hgi : ∀ i j, |gi i j|≤B)
 10776      (hAC : TensorErrorBound epsilon A C) :
 10777      TensorErrorBound ((1+8*G*B)*epsilon) (traceReverse g gi A) (traceReverse g gi C) := by
 10778    have ht := trace_product_error hB gi A C hgi hAC
 10779    have heps : 0 ≤ epsilon := (abs_nonneg _).trans (hAC 0 0)
 10780    intro i j
 10781    change |(A i j-(Matrix.trace (gi*A)/2)*g i j)-
 10782      (C i j-(Matrix.trace (gi*C)/2)*g i j)|≤_
 10783    have he : (A i j-(Matrix.trace (gi*A)/2)*g i j)-
 10784        (C i j-(Matrix.trace (gi*C)/2)*g i j)=
 10785        (A i j-C i j)-(Matrix.trace (gi*A)-Matrix.trace (gi*C))/2*g i j := by ring
 10786    rw [he]
 10787    calc
 10788      |(A i j-C i j)-(Matrix.trace (gi*A)-Matrix.trace (gi*C))/2*g i j|
 10789          ≤ |A i j-C i j|+|(Matrix.trace (gi*A)-Matrix.trace (gi*C))/2*g i j| :=
 10790        abs_sub _ _
 10791      _ ≤ epsilon+(16*B*epsilon/2)*G := by
 10792        apply add_le_add (hAC i j)
 10793        rw [abs_mul,abs_div,abs_of_pos (show (0:ℝ)<2 by norm_num)]
 10794        exact mul_le_mul (div_le_div_of_nonneg_right ht (by norm_num)) (hg i j)
 10795          (abs_nonneg _) (by positivity)
 10796      _ = (1+8*G*B)*epsilon := by ring
 10797  
 10798  /-- The metric and its inverse are fixed here. This is not a stability claim for curvature. -/
 10799  theorem decoded_source_error {delta B G : ℝ} (hd : 0≤delta) (hB : 0≤B)
 10800      (g gi : Tensor4) (hg : ∀ i j, |g i j|≤G) (hgi : ∀ i j, |gi i j|≤B)
 10801      (s r : ResponseSamples) (hs : SampleErrorBound delta s r) :
 10802      TensorErrorBound ((1+8*G*B)*(3*delta/(2*Real.pi)))
 10803        (decodeSource g gi s) (decodeSource g gi r) := by
 10804    have h := trace_reverse_error hB g gi _ _ hg hgi
 10805      (decoded_response_error (by positivity) _ _ (normalized_samples_error s r hs))
 10806    convert! h using 1; ring
 10807  
 10808  theorem finite_difference_response_error {observed exact response t noise remainder : ℝ}
 10809      (ht : t≠0) (hnoise : |observed-exact|≤noise)
 10810      (hremainder : |exact-response*t^2|≤remainder*t^4) :
 10811      |observed/t^2-response|≤noise/t^2+remainder*t^2 := by
 10812    have h0 : 0<t^2 := sq_pos_of_ne_zero ht
 10813    have h : |observed-response*t^2|≤noise+remainder*t^4 := by
 10814      calc
 10815        |observed-response*t^2|≤|observed-exact|+|exact-response*t^2| :=
 10816          abs_sub_le _ _ _
 10817        _ ≤ noise+remainder*t^4 := add_le_add hnoise hremainder
 10818    have hh := div_le_div_of_nonneg_right h h0.le
 10819    have he : observed/t^2-response=(observed-response*t^2)/t^2 := by
 10820      field_simp [ht]
 10821    rw [he,abs_div,abs_of_pos h0]
 10822    calc
 10823      _ ≤ (noise+remainder*t^4)/t^2 := hh
 10824      _ = noise/t^2+remainder*t^2 := by field_simp [ht]
 10825  
 10826  theorem measured_samples_error {t noise remainder : ℝ} (ht : t≠0)
 10827      (observed exact response : ResponseSamples)
 10828      (hn : ∀ i, |observed i-exact i|≤noise)
 10829      (hr : ∀ i, |exact i-response i*t^2|≤remainder*t^4) :
 10830      SampleErrorBound (noise/t^2+remainder*t^2) (fun i => observed i/t^2) response :=
 10831    fun i => finite_difference_response_error ht (hn i) (hr i)
 10832  
 10833  theorem measured_source_error {t noise remainder B G : ℝ} (ht : t≠0)
 10834      (hn0 : 0≤noise) (hr0 : 0≤remainder) (hB : 0≤B)
 10835      (g gi : Tensor4) (hg : ∀ i j, |g i j|≤G) (hgi : ∀ i j, |gi i j|≤B)
 10836      (observed exact response : ResponseSamples)
 10837      (hn : ∀ i, |observed i-exact i|≤noise)
 10838      (hr : ∀ i, |exact i-response i*t^2|≤remainder*t^4) :
 10839      TensorErrorBound ((1+8*G*B)*(3*(noise/t^2+remainder*t^2)/(2*Real.pi)))
 10840        (decodeSource g gi (fun i => observed i/t^2)) (decodeSource g gi response) :=
 10841    decoded_source_error (by positivity) hB g gi hg hgi _ _
 10842      (measured_samples_error ht observed exact response hn hr)
 10843  
 10844  #print axioms SampleErrorBound
 10845  #print axioms TensorErrorBound
 10846  #print axioms three_term_error
 10847  #print axioms decoded_response_error
 10848  #print axioms normalized_samples_error
 10849  #print axioms trace_product_error
 10850  #print axioms trace_reverse_error
 10851  #print axioms decoded_source_error
 10852  #print axioms finite_difference_response_error
 10853  #print axioms measured_samples_error
 10854  #print axioms measured_source_error
 10855  end
 10856  end ChatgptAudit.ResponseError
 10857  ''',
 10858      "TGLExt/SelectedFisherLorentzMetric.lean":
 10859  r'''-- ---------------------------------------------------------------------
 10860  -- PEDRA DA BANCADA CHATGPT — LOTE 063..066 (09/09/2026, noite), transposta em 10/09/2026 (ENTREGA_067 = elo do lote)
 10861  -- Os 21 modulos restantes da bancada (elos 83 -> 93 -> 98 da cadeia de copias integradas; 77 ja na v338).
 10862  --   063 (6 modulos, 113 teoremas): RESPOSTA GIBBS ANTES DA FONTE — protocolo misto (W = X + Z, medicao Z, s = v^2 t^2):
 10863  --     igualdade das respostas de entropia e energia de referencia na ordem quadratica; a fonte calculada da resposta com
 10864  --     conservacao por closed/wave; o seletor transporta o registro; O LIMITE LOCAL DE INTERACOES EXTENSIVAS (Lean);
 10865  --     a lei fisica de area e a metrica seguem entradas. [DERIVED, escrito]: Araki/GNS, tempo global, KMS no fecho C*.
 10866  --   065 (10 modulos, 108 teoremas): estabilidade do prefixo do caracter, resolucao finita, controle de malha do
 10867  --     registro, cotas de erro da resposta finita, precisao finita de Gibbs misto, janela de amostragem; METRICA DE
 10868  --     FISHER-LORENTZ SELECIONADA, variacao da densidade de materia escalar, ponte Fisher-Gibbs, CONSERVACAO sigma.
 10869  --   066 (5 modulos, 67 teoremas): sigma DOS MESMOS P (phi_j = sqrt(P_j/(1 - P_s))), resposta de Gibbs ASSINADA (dois
 10870  --     sinais com probabilidades positivas), esperanca negativa renormalizada, cobertura, reconstrucao por DEZ LIMITES
 10871  --     (SignedGibbsFiniteRecord); T e entrada; nao se identifica o observavel com stress de QFT.
 10872  --   Estatuto: [REAL] o compilado; [INPUT] a lei de area, a metrica, T, a acao/particao; [DERIVED + KNOWN] Araki, GNS,
 10873  --   KMS C*; [OPEN] correspondencia geral de selecao/materia/protocolo/area, realizacao interagente, anomalias, UV.
 10874  --   As ENTREGAS 067..087 sao MATEMATICA ESCRITA REVISADA (CAS, sem Lean) — registradas no diario e no Atlas como
 10875  --   [DERIVED], nao como flags; a propria bancada: "nao promover demonstracoes escritas a flags de compilacao".
 10876  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (98 -> 93 -> 83 -> 77...),
 10877  --   77 ja no kernel pulados; 21/21 hashes lidos dos bytes; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 10878  --   21/21 contra o kernel v338, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 10879  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 10880  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 10881  -- ---------------------------------------------------------------------
 10882  import TGLExt.FisherInformationTensor
 10883  import TGLExt.GeneralAngularTensorCodec
 10884  import TGLExt.GeneralMetricEinstein
 10885  import Mathlib.Analysis.Matrix.Order
 10886  
 10887  set_option autoImplicit false
 10888  set_option maxHeartbeats 4000000
 10889  namespace ChatgptAudit.SelectedFisher
 10890  open Matrix TGLExt ChatgptAudit ChatgptAudit.FisherField
 10891  open ChatgptAudit.Coherent023 ChatgptAudit.AngularTensorCodec
 10892  open ChatgptAudit.GeneralMetric ChatgptAudit.Micro021
 10893  open scoped MatrixOrder ContDiff
 10894  noncomputable section
 10895  
 10896  /-- A signed reading of a positive information tensor, with a selected covector. -/
 10897  def reflectedMetric (F : Tensor4) (c : Coordinate4) : Tensor4 :=
 10898    (2 / tensorQuad F⁻¹ c) • vecMulVec c c - F
 10899  
 10900  def reflectedInverse (F : Tensor4) (c : Coordinate4) : Tensor4 :=
 10901    (2 / tensorQuad F⁻¹ c) • vecMulVec (F⁻¹ *ᵥ c) (F⁻¹ *ᵥ c) - F⁻¹
 10902  
 10903  theorem positive_gram_factor (F : Tensor4) (hF : F.PosDef) :
 10904      ∃ B : Tensor4, IsUnit B.det ∧ Bᵀ * B = F := by
 10905    obtain ⟨B, hB⟩ := CStarAlgebra.nonneg_iff_eq_star_mul_self.mp hF.posSemidef.nonneg
 10906    have hb : Bᵀ * B = F := by simpa only [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial] using hB.symm
 10907    refine ⟨B, ?_, hb⟩
 10908    apply isUnit_iff_ne_zero.mpr
 10909    intro hz
 10910    have hh := congrArg Matrix.det hb
 10911    rw [Matrix.det_mul, Matrix.det_transpose, hz, zero_mul] at hh
 10912    exact (ne_of_gt hF.det_pos) hh.symm
 10913  
 10914  /-- An explicit orthogonal reflection whose first row is a prescribed unit vector. -/
 10915  theorem unit_vector_frame (z : Coordinate4) (hz : z ⬝ᵥ z = 1) :
 10916      ∃ Q : Tensor4, Qᵀ * Q = 1 ∧ Q 0 = z := by
 10917    let e : Coordinate4 := Pi.single 0 1
 10918    let w : Coordinate4 := e-z
 10919    have hez : e ⬝ᵥ z = z 0 := by norm_num [e, dotProduct, Fin.sum_univ_four, Pi.single_apply]
 10920    have hze : z ⬝ᵥ e = z 0 := by norm_num [e, dotProduct, Fin.sum_univ_four, Pi.single_apply]
 10921    have hee : e ⬝ᵥ e = 1 := by norm_num [e, dotProduct, Fin.sum_univ_four, Pi.single_apply]
 10922    have hw : w ⬝ᵥ w = 2*(1-z 0) := by
 10923      dsimp [w]
 10924      rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, hee, hez, hze, hz]
 10925      ring
 10926    by_cases hzero : 1-z 0=0
 10927    · have hww : w ⬝ᵥ w=0 := by rw [hw,hzero,mul_zero]
 10928      have hw0 : w=0 := dotProduct_self_eq_zero.mp hww
 10929      have he : e=z := sub_eq_zero.mp hw0
 10930      refine ⟨1, by simp, ?_⟩
 10931      rw [←he]
 10932      ext j
 10933      simp [e, Matrix.one_apply, Pi.single_apply, eq_comm]
 10934    · let k : ℝ := 1/(1-z 0)
 10935      let W : Tensor4 := vecMulVec w w
 10936      let Q : Tensor4 := 1-k • W
 10937      have hWW : W*W=(w ⬝ᵥ w) • W := by
 10938        simp [W, Matrix.vecMulVec_mul_vecMulVec]
 10939      have hWT : Wᵀ=W := Matrix.transpose_vecMulVec _ _
 10940      have hQT : Qᵀ=Q := by simp [Q,hWT]
 10941      have hQ : Qᵀ*Q=1 := by
 10942        rw [hQT]
 10943        dsimp [Q]
 10944        rw [sub_mul, mul_sub, mul_sub, one_mul, mul_one, one_mul,
 10945          Matrix.smul_mul, Matrix.mul_smul, hWW, smul_smul, smul_smul]
 10946        have hk : k*k*(w ⬝ᵥ w)=k+k := by rw [hw]; dsimp [k]; field_simp; ring
 10947        rw [hk, add_smul]
 10948        abel
 10949      refine ⟨Q,hQ,?_⟩
 10950      ext j
 10951      have hw0 : w 0=1-z 0 := by simp [w,e]
 10952      change (1:Tensor4) 0 j-k*(w 0*w j)=z j
 10953      rw [hw0]
 10954      have hk0 : k*(1-z 0)=1 := by dsimp [k]; field_simp
 10955      rw [←mul_assoc,hk0,one_mul]
 10956      have hident : (1:Tensor4) 0 j=e j := by simp [e, Matrix.one_apply, Pi.single_apply, eq_comm]
 10957      rw [hident]
 10958      simp [w]
 10959  
 10960  theorem eta_congruence_by_first_row (E : Tensor4) :
 10961      Eᵀ * eta4 * E = (2:ℝ) • vecMulVec (E 0) (E 0) - Eᵀ*E := by
 10962    ext i j
 10963    norm_num [Matrix.mul_apply, Matrix.transpose_apply, eta4, Fin.sum_univ_four,
 10964      Matrix.vecMulVec, Matrix.sub_apply, Matrix.smul_apply, Matrix.diagonal_apply,
 10965      Matrix.cons_val_two, Matrix.cons_val_three, Matrix.head_cons, Matrix.tail_cons]
 10966    ring
 10967  
 10968  theorem reflected_metric_symmetric (F : Tensor4) (c : Coordinate4) (hF : Fᵀ=F) :
 10969      (reflectedMetric F c)ᵀ=reflectedMetric F c := by
 10970    simp [reflectedMetric, Matrix.transpose_vecMulVec, hF]
 10971  
 10972  theorem clock_norm_positive (F : Tensor4) (hF : F.PosDef)
 10973      (c : Coordinate4) (hc : c≠0) : 0<tensorQuad F⁻¹ c := by
 10974    simpa only [tensorQuad, star_trivial] using hF.inv.dotProduct_mulVec_pos hc
 10975  
 10976  theorem reflected_metric_lorentz (F : Tensor4) (hF : F.PosDef)
 10977      (c : Coordinate4) (hc : c≠0) : LorentzByCongruence (reflectedMetric F c) := by
 10978    obtain ⟨B,hB,hBF⟩ := positive_gram_factor F hF
 10979    let D := B⁻¹
 10980    have hDB : D*B=1 := Matrix.nonsing_inv_mul B hB
 10981    have hBD : B*D=1 := Matrix.mul_nonsing_inv B hB
 10982    have hi : F⁻¹=D*Dᵀ := by rw [←hBF, Matrix.mul_inv_rev, Matrix.transpose_nonsing_inv]
 10983    let w : Coordinate4 := Dᵀ*ᵥc
 10984    have hcB : Bᵀ*ᵥw=c := by
 10985      dsimp [w]
 10986      rw [Matrix.mulVec_mulVec, ←Matrix.transpose_mul, hDB, Matrix.transpose_one, Matrix.one_mulVec]
 10987    let a : ℝ := tensorQuad F⁻¹ c
 10988    have ha : 0<a := clock_norm_positive F hF c hc
 10989    have hw : w ⬝ᵥ w=a := by
 10990      dsimp [a,tensorQuad,w]
 10991      rw [hi, ←Matrix.mulVec_mulVec, dotProduct_mulVec, ←Matrix.mulVec_transpose]
 10992      simp only [Matrix.transpose_transpose, dotProduct_comm]
 10993    let z : Coordinate4 := (Real.sqrt a)⁻¹ • w
 10994    have hs : Real.sqrt a≠0 := ne_of_gt (Real.sqrt_pos.2 ha)
 10995    have hz : z ⬝ᵥ z=1 := by
 10996      dsimp [z]
 10997      rw [smul_dotProduct, dotProduct_smul, hw]
 10998      simp only [smul_eq_mul]
 10999      field_simp
 11000      exact (Real.sq_sqrt ha.le).symm
 11001    obtain ⟨Q,hQ,hQ0⟩ := unit_vector_frame z hz
 11002    let E := Q*B
 11003    have hEE : Eᵀ*E=F := by
 11004      dsimp [E]
 11005      rw [Matrix.transpose_mul]
 11006      calc Bᵀ*Qᵀ*(Q*B)=Bᵀ*(Qᵀ*Q)*B := by noncomm_ring
 11007           _ = F := by rw [hQ,mul_one,hBF]
 11008    have hE0 : E 0=(Real.sqrt a)⁻¹ • c := by
 11009      calc E 0 = Q 0 ᵥ* B := rfl
 11010           _ = z ᵥ* B := by rw [hQ0]
 11011           _ = (Real.sqrt a)⁻¹ • c := by
 11012             dsimp [z]
 11013             rw [Matrix.smul_vecMul, ←Matrix.mulVec_transpose, hcB]
 11014    have hEd : IsUnit E.det := by
 11015      apply isUnit_iff_ne_zero.mpr
 11016      intro hzE
 11017      have hh := congrArg Matrix.det hEE
 11018      rw [Matrix.det_mul, Matrix.det_transpose, hzE, zero_mul] at hh
 11019      exact (ne_of_gt hF.det_pos) hh.symm
 11020    refine ⟨E,hEd,?_⟩
 11021    rw [eta_congruence_by_first_row,hEE,hE0]
 11022    ext i j
 11023    simp only [reflectedMetric, Matrix.sub_apply, Matrix.smul_apply,
 11024      Matrix.vecMulVec, Matrix.of_apply, Pi.smul_apply, smul_eq_mul]
 11025    change 2/(a)*(c i*c j)-F i j=2*((Real.sqrt a)⁻¹*c i*((Real.sqrt a)⁻¹*c j))-F i j
 11026    congr 1
 11027    field_simp
 11028    rw [Real.sq_sqrt ha.le]
 11029    ring
 11030  
 11031  theorem reflected_inverse_right (F : Tensor4) (hF : F.PosDef)
 11032      (c : Coordinate4) (hc : c≠0) : reflectedMetric F c * reflectedInverse F c = 1 := by
 11033    let a : ℝ := tensorQuad F⁻¹ c
 11034    let k : ℝ := 2/a
 11035    let v : Coordinate4 := F⁻¹ *ᵥ c
 11036    have ha : a≠0 := ne_of_gt (clock_norm_positive F hF c hc)
 11037    have hFi : F*F⁻¹=1 := Matrix.mul_nonsing_inv F (isUnit_iff_ne_zero.mpr (ne_of_gt hF.det_pos))
 11038    have hFv : F*ᵥv=c := by dsimp [v]; rw [Matrix.mulVec_mulVec,hFi,Matrix.one_mulVec]
 11039    have hsym : (F⁻¹)ᵀ=F⁻¹ := by
 11040      simpa only [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] using hF.inv.isHermitian
 11041    have hcv : c ᵥ*F⁻¹=v := by rw [←Matrix.mulVec_transpose,hsym]
 11042    have hdot : c ⬝ᵥ v=a := rfl
 11043    change (k • vecMulVec c c-F)*(k • vecMulVec v v-F⁻¹)=1
 11044    rw [sub_mul,mul_sub,mul_sub,Matrix.smul_mul,Matrix.mul_smul,
 11045      Matrix.vecMulVec_mul_vecMulVec,Matrix.vecMulVec_smul,hdot,
 11046      Matrix.smul_mul,Matrix.vecMulVec_mul,hcv,Matrix.mul_smul,Matrix.mul_vecMulVec,hFv,hFi]
 11047    ext i j
 11048    simp only [Matrix.sub_apply,Matrix.smul_apply,smul_eq_mul,smul_smul,Matrix.vecMulVec_apply]
 11049    dsimp [k]
 11050    field_simp
 11051    ring
 11052  
 11053  theorem reflected_inverse_eq (F : Tensor4) (hF : F.PosDef)
 11054      (c : Coordinate4) (hc : c≠0) : reflectedInverse F c=(reflectedMetric F c)⁻¹ := by
 11055    have hm := reflected_metric_lorentz F hF c hc
 11056    have hl : (reflectedMetric F c)⁻¹*reflectedMetric F c=1 :=
 11057      Matrix.nonsing_inv_mul _ (isUnit_iff_ne_zero.mpr
 11058        (ne_of_lt (lorentz_metric_det_negative _ hm)))
 11059    calc reflectedInverse F c = 1*reflectedInverse F c := (one_mul _).symm
 11060         _ = ((reflectedMetric F c)⁻¹*reflectedMetric F c)*reflectedInverse F c := by rw [hl]
 11061         _ = (reflectedMetric F c)⁻¹ := by rw [mul_assoc,reflected_inverse_right F hF c hc,mul_one]
 11062  
 11063  theorem reflected_inverse_left (F : Tensor4) (hF : F.PosDef)
 11064      (c : Coordinate4) (hc : c≠0) : reflectedInverse F c*reflectedMetric F c=1 := by
 11065    rw [reflected_inverse_eq F hF c hc]
 11066    exact Matrix.nonsing_inv_mul _ (isUnit_iff_ne_zero.mpr
 11067      (ne_of_lt (lorentz_metric_det_negative _ (reflected_metric_lorentz F hF c hc))))
 11068  
 11069  theorem smooth_positive_inverse (U : Set Coordinate4) (F : TensorField4)
 11070      (hF : SmoothMatrixOn U F) (hp : ∀ x∈U, (F x).PosDef) :
 11071      SmoothMatrixOn U (fun x => (F x)⁻¹) := by
 11072    have hd := (smooth_metric_determinant U F hF).inv
 11073      (fun x hx => ne_of_gt (hp x hx).det_pos)
 11074    have ha := smooth_metric_adjugate U F hF
 11075    intro i j
 11076    simpa only [Matrix.inv_def,Ring.inverse_eq_inv',Matrix.smul_apply,smul_eq_mul] using hd.mul (ha i j)
 11077  
 11078  theorem smooth_clock_square (U : Set Coordinate4) (F : TensorField4) (c : CovectorField4)
 11079      (hF : SmoothMatrixOn U F) (hc : SmoothVectorOn U c) :
 11080      ContDiffOn ℝ ∞ (fun x => tensorQuad (F x) (c x)) U := by
 11081    change ContDiffOn ℝ ∞ (fun x => ∑ i, c x i * (∑ j, F x i j*c x j)) U
 11082    apply ContDiffOn.sum
 11083    intro i _
 11084    apply (hc i).mul
 11085    apply ContDiffOn.sum
 11086    intro j _
 11087    exact (hF i j).mul (hc j)
 11088  
 11089  theorem reflected_metric_smooth (U : Set Coordinate4) (F : TensorField4) (c : CovectorField4)
 11090      (hF : SmoothMatrixOn U F) (hc : SmoothVectorOn U c)
 11091      (hp : ∀ x∈U, (F x).PosDef) (hn : ∀ x∈U, c x≠0) :
 11092      SmoothMatrixOn U (fun x => reflectedMetric (F x) (c x)) := by
 11093    have hi := smooth_positive_inverse U F hF hp
 11094    have ha := smooth_clock_square U (fun x => (F x)⁻¹) c hi hc
 11095    have hk : ContDiffOn ℝ ∞ (fun x => 2/tensorQuad (F x)⁻¹ (c x)) U :=
 11096      contDiffOn_const.div ha (fun x hx => ne_of_gt (clock_norm_positive _ (hp x hx) _ (hn x hx)))
 11097    intro i j
 11098    exact (hk.mul ((hc i).mul (hc j))).sub (hF i j)
 11099  
 11100  /-- Probability observations and their rank/clock certificates. No metric is stored. -/
 11101  structure SelectedProbabilityData (ι : Type) [Fintype ι] (U : Set Coordinate4) where
 11102    probabilities : Coordinate4 → ι → ℝ
 11103    normalized : ∀ x, ∑ i, probabilities x i=1
 11104    positive : ∀ x∈U, ∀ i, 0<probabilities x i
 11105    smooth : ∀ i, ContDiffOn ℝ ∞ (fun x => probabilities x i) U
 11106    differential_injective : ∀ x∈U, Function.Injective (directionalVariation probabilities x)
 11107    selected : ι
 11108    clock_nonzero : ∀ x∈U, probabilityDifferential probabilities x selected≠0
 11109  
 11110  variable {ι : Type} [Fintype ι] {U : Set Coordinate4}
 11111  
 11112  def selectedFisher (P : SelectedProbabilityData ι U) : TensorField4 :=
 11113    fisherTensorField P.probabilities
 11114  
 11115  def selectedClock (P : SelectedProbabilityData ι U) : CovectorField4 :=
 11116    fun x => probabilityDifferential P.probabilities x P.selected
 11117  
 11118  def selectedMetric (P : SelectedProbabilityData ι U) : TensorField4 :=
 11119    fun x => reflectedMetric (selectedFisher P x) (selectedClock P x)
 11120  
 11121  theorem selected_fisher_positive (P : SelectedProbabilityData ι U) (x : Coordinate4) (hx : x∈U) :
 11122      (selectedFisher P x).PosDef := by
 11123    apply Matrix.PosDef.of_dotProduct_mulVec_pos
 11124    · simpa only [selectedFisher,Matrix.IsHermitian,Matrix.conjTranspose_eq_transpose_of_trivial] using
 11125        fisher_field_symmetric P.probabilities x
 11126    · intro v hv
 11127      change 0<tensorQuad (fisherTensorField P.probabilities x) v
 11128      apply (fisher_tensor_positive_iff _ _ (P.positive x hx) v).2
 11129      intro hz
 11130      apply hv
 11131      apply P.differential_injective x hx
 11132      change directionalVariation P.probabilities x v=directionalVariation P.probabilities x 0
 11133      change directionalVariation P.probabilities x v=0 at hz
 11134      rw [hz]
 11135      ext i
 11136      change (0:ℝ)=covectorRead (probabilityDifferential P.probabilities x i) (0:Coordinate4)
 11137      simp [covectorRead,dotProduct]
 11138  
 11139  theorem selected_metric_lorentz (P : SelectedProbabilityData ι U) (x : Coordinate4) (hx : x∈U) :
 11140      LorentzByCongruence (selectedMetric P x) :=
 11141    reflected_metric_lorentz _ (selected_fisher_positive P x hx) _ (P.clock_nonzero x hx)
 11142  
 11143  theorem selected_clock_smooth (P : SelectedProbabilityData ι U) (hU : IsOpen U) :
 11144      SmoothVectorOn U (selectedClock P) := by
 11145    intro i
 11146    exact coordinatePartial_smooth U hU _ (P.smooth P.selected) i
 11147  
 11148  theorem selected_metric_smooth (P : SelectedProbabilityData ι U) (hU : IsOpen U) :
 11149      SmoothMatrixOn U (selectedMetric P) :=
 11150    reflected_metric_smooth U (selectedFisher P) (selectedClock P)
 11151      (fisher_field_smooth U hU P.probabilities P.smooth P.positive)
 11152      (selected_clock_smooth P hU) (selected_fisher_positive P) P.clock_nonzero
 11153  
 11154  theorem selected_metric_inverse (P : SelectedProbabilityData ι U) (x : Coordinate4) (hx : x∈U) :
 11155      (selectedMetric P x)⁻¹=reflectedInverse (selectedFisher P x) (selectedClock P x) :=
 11156    (reflected_inverse_eq _ (selected_fisher_positive P x hx) _ (P.clock_nonzero x hx)).symm
 11157  
 11158  theorem selected_metric_inverse_smooth (P : SelectedProbabilityData ι U) (hU : IsOpen U) :
 11159      SmoothMatrixOn U (metricInverse (selectedMetric P)) :=
 11160    constructed_metric_inverse_smooth U (selectedMetric P) (selected_metric_smooth P hU)
 11161      (selected_metric_lorentz P)
 11162  
 11163  /-- The existing codec is only an output adapter for the metric already derived from P. -/
 11164  def selectedLorentzRecord (P : SelectedProbabilityData ι U) (hU : IsOpen U) :
 11165      LorentzProbabilityRecord U :=
 11166    encodeLorentzRecord U (selectedMetric P) (selected_metric_smooth P hU) (selected_metric_lorentz P)
 11167  
 11168  theorem selected_record_decodes_derived_metric (P : SelectedProbabilityData ι U) (hU : IsOpen U) :
 11169      decodeRecord (selectedLorentzRecord P hU).data=selectedMetric P :=
 11170    decode_encoded_record U (selectedMetric P) (selected_metric_smooth P hU)
 11171  
 11172  /-- The same observations have a normalized actual diagonal curve along each coordinate line. -/
 11173  theorem selected_probability_curve_fisher (P : SelectedProbabilityData ι U) (hU : IsOpen U)
 11174      (x v : Coordinate4) (hx : x∈U) :
 11175      diagonalFisher (P.probabilities x)
 11176        ((probabilityFieldCurve U hU P.probabilities P.smooth P.normalized x v hx).tangent 0) =
 11177        tensorQuad (selectedFisher P x) v :=
 11178    probability_field_curve_fisher U hU P.probabilities P.smooth P.normalized x v hx
 11179  
 11180  theorem zero_clock_control (F : Tensor4) : reflectedMetric F 0 = -F := by
 11181    simp [reflectedMetric]
 11182  
 11183  
 11184  #print axioms reflectedMetric
 11185  #print axioms reflectedInverse
 11186  #print axioms positive_gram_factor
 11187  #print axioms unit_vector_frame
 11188  #print axioms eta_congruence_by_first_row
 11189  #print axioms reflected_metric_symmetric
 11190  #print axioms clock_norm_positive
 11191  #print axioms reflected_metric_lorentz
 11192  #print axioms reflected_inverse_right
 11193  #print axioms reflected_inverse_eq
 11194  #print axioms reflected_inverse_left
 11195  #print axioms smooth_positive_inverse
 11196  #print axioms smooth_clock_square
 11197  #print axioms reflected_metric_smooth
 11198  #print axioms SelectedProbabilityData
 11199  #print axioms selectedFisher
 11200  #print axioms selectedClock
 11201  #print axioms selectedMetric
 11202  #print axioms selected_fisher_positive
 11203  #print axioms selected_metric_lorentz
 11204  #print axioms selected_clock_smooth
 11205  #print axioms selected_metric_smooth
 11206  #print axioms selected_metric_inverse
 11207  #print axioms selected_metric_inverse_smooth
 11208  #print axioms selectedLorentzRecord
 11209  #print axioms selected_record_decodes_derived_metric
 11210  #print axioms selected_probability_curve_fisher
 11211  #print axioms zero_clock_control
 11212  end
 11213  end ChatgptAudit.SelectedFisher
 11214  ''',
 11215      "TGLExt/ScalarMatterDensityVariation.lean":
 11216  r'''-- ---------------------------------------------------------------------
 11217  -- PEDRA DA BANCADA CHATGPT — LOTE 063..066 (09/09/2026, noite), transposta em 10/09/2026 (ENTREGA_067 = elo do lote)
 11218  -- Os 21 modulos restantes da bancada (elos 83 -> 93 -> 98 da cadeia de copias integradas; 77 ja na v338).
 11219  --   063 (6 modulos, 113 teoremas): RESPOSTA GIBBS ANTES DA FONTE — protocolo misto (W = X + Z, medicao Z, s = v^2 t^2):
 11220  --     igualdade das respostas de entropia e energia de referencia na ordem quadratica; a fonte calculada da resposta com
 11221  --     conservacao por closed/wave; o seletor transporta o registro; O LIMITE LOCAL DE INTERACOES EXTENSIVAS (Lean);
 11222  --     a lei fisica de area e a metrica seguem entradas. [DERIVED, escrito]: Araki/GNS, tempo global, KMS no fecho C*.
 11223  --   065 (10 modulos, 108 teoremas): estabilidade do prefixo do caracter, resolucao finita, controle de malha do
 11224  --     registro, cotas de erro da resposta finita, precisao finita de Gibbs misto, janela de amostragem; METRICA DE
 11225  --     FISHER-LORENTZ SELECIONADA, variacao da densidade de materia escalar, ponte Fisher-Gibbs, CONSERVACAO sigma.
 11226  --   066 (5 modulos, 67 teoremas): sigma DOS MESMOS P (phi_j = sqrt(P_j/(1 - P_s))), resposta de Gibbs ASSINADA (dois
 11227  --     sinais com probabilidades positivas), esperanca negativa renormalizada, cobertura, reconstrucao por DEZ LIMITES
 11228  --     (SignedGibbsFiniteRecord); T e entrada; nao se identifica o observavel com stress de QFT.
 11229  --   Estatuto: [REAL] o compilado; [INPUT] a lei de area, a metrica, T, a acao/particao; [DERIVED + KNOWN] Araki, GNS,
 11230  --   KMS C*; [OPEN] correspondencia geral de selecao/materia/protocolo/area, realizacao interagente, anomalias, UV.
 11231  --   As ENTREGAS 067..087 sao MATEMATICA ESCRITA REVISADA (CAS, sem Lean) — registradas no diario e no Atlas como
 11232  --   [DERIVED], nao como flags; a propria bancada: "nao promover demonstracoes escritas a flags de compilacao".
 11233  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (98 -> 93 -> 83 -> 77...),
 11234  --   77 ja no kernel pulados; 21/21 hashes lidos dos bytes; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 11235  --   21/21 contra o kernel v338, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 11236  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 11237  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 11238  -- ---------------------------------------------------------------------
 11239  import TGLExt.MetricEinsteinVariation
 11240  import TGLExt.MixedGibbsGravitationalBridge
 11241  import TGLExt.ConeVolumeReconstruction
 11242  import Mathlib.Analysis.Calculus.FDeriv.Analytic
 11243  import Mathlib.Analysis.Calculus.Deriv.Abs
 11244  import Mathlib.Analysis.SpecialFunctions.Sqrt
 11245  
 11246  set_option autoImplicit false
 11247  set_option maxHeartbeats 4000000
 11248  namespace ChatgptAudit.ScalarMatterVariation
 11249  open Matrix Filter Topology Set
 11250    ChatgptAudit.MetricVariation ChatgptAudit.Coherent023
 11251    ChatgptAudit.FiniteCoherentSource ChatgptAudit.ConeVolume
 11252  noncomputable section
 11253  
 11254  def determinantMultilinear : ContinuousMultilinearMap ℝ (fun _ : Fin 4 => Fin 4 → ℝ) ℝ :=
 11255    { Matrix.detRowAlternating.toMultilinearMap with cont := continuous_id.matrix_det }
 11256  
 11257  theorem determinant_row_first_variation (g h : Tensor4) :
 11258      HasDerivAt (fun t : ℝ => (g+t • h).det)
 11259        (∑ i : Fin 4, (Matrix.updateRow g i (h i)).det) 0 := by
 11260    have H := (determinantMultilinear.hasFDerivAt g).comp_hasDerivAt_of_eq
 11261      (0:ℝ) (matrix_affine_derivative g h) (by simp)
 11262    convert! H using 1
 11263  
 11264  theorem determinant_row_replacement (g h : Tensor4) (hg : IsUnit g) (i : Fin 4) :
 11265      (Matrix.updateRow g i (h i)).det = (h*g⁻¹) i i * g.det := by
 11266    have hl : h*g⁻¹*g=h := by rw [Matrix.mul_assoc,Matrix.nonsing_inv_mul _ (g.isUnit_iff_isUnit_det.mp hg),Matrix.mul_one]
 11267    have he : h i = ∑ j : Fin 4, (h*g⁻¹) i j • g j := by
 11268      funext k
````
