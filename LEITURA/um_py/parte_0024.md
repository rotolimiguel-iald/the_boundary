<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 24 de 542 · reading edition, part 24 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 27.884 a 29.216 do um.py; bytes [1727335, 1797964) da fonte (o original exato desta faixa: `curl -L -r 1727335-1797963 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0023.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0025.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0024.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 27884  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 27885  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 27886  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 27887  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 27888  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 27889  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 27890  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 27891  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 27892  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 27893  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 27894  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 27895  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 27896  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 27897  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 27898  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 27899  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 27900  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 27901  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 27902  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 27903  -- ---------------------------------------------------------------------
 27904  import TGLExt.UnitaryCocycleUniqueness
 27905  import TGLExt.LocalInteractionGenerator
 27906  import TGLExt.LocalInteractionDynamics
 27907  
 27908  set_option autoImplicit false
 27909  set_option maxHeartbeats 800000
 27910  namespace ChatgptAudit.LocalUniqueness
 27911  open TGLExt ChatgptAudit.UnitaryDuhamel ChatgptAudit.LocalInteraction
 27912    ChatgptAudit.LocalCocycle ChatgptAudit.LocalGenerator ChatgptAudit.LocalDynamics
 27913    ChatgptAudit.CocycleUniqueness
 27914  noncomputable section
 27915  
 27916  theorem local_cocycle_unique (P : SiteProfile) (c : LocalInteractionData P)
 27917      (u : ℝ → Operator P)
 27918      (hc : ∀ s t, u (s+t) = u s * modularConjugation P s (u t))
 27919      (hd : HasDerivAt u (Complex.I • localPotential P c) 0)
 27920      (h0 : u 0 = 1) : u = localCocycle P c :=
 27921    canonical_cocycle_unique_from_derivative P u (localCocycle P c) (localPotential P c)
 27922      (local_potential_selfadjoint P c) hc (local_cocycle_twisted P c)
 27923      hd (local_cocycle_generator_zero P c) h0 (local_cocycle_zero P c)
 27924      (local_cocycle_unitary P c)
 27925  
 27926  theorem same_potential_same_cocycle (P : SiteProfile) (c d : LocalInteractionData P)
 27927      (h : localPotential P c = localPotential P d) :
 27928      localCocycle P c = localCocycle P d := by
 27929    apply local_cocycle_unique P d (localCocycle P c) (local_cocycle_twisted P c)
 27930    · rw [← h]
 27931      exact local_cocycle_generator_zero P c
 27932    · exact local_cocycle_zero P c
 27933  
 27934  theorem same_potential_same_dynamics (P : SiteProfile) (c d : LocalInteractionData P)
 27935      (h : localPotential P c = localPotential P d) (t : ℝ) (A : Operator P) :
 27936      localDynamics P c t A = localDynamics P d t A := by
 27937    simp only [local_dynamics_formula, same_potential_same_cocycle P c d h]
 27938  
 27939  theorem same_cocycle_same_potential (P : SiteProfile) (c d : LocalInteractionData P)
 27940      (h : localCocycle P c = localCocycle P d) :
 27941      localPotential P c = localPotential P d := by
 27942    have hc := local_cocycle_generator_zero P c
 27943    rw [h] at hc
 27944    have he := hc.unique (local_cocycle_generator_zero P d)
 27945    have hz : Complex.I • (localPotential P c - localPotential P d) = 0 := by
 27946      rw [smul_sub, he, sub_self]
 27947    exact sub_eq_zero.mp ((smul_eq_zero.mp hz).resolve_left Complex.I_ne_zero)
 27948  
 27949  theorem potential_eq_iff_cocycle_eq (P : SiteProfile) (c d : LocalInteractionData P) :
 27950      localPotential P c = localPotential P d ↔ localCocycle P c = localCocycle P d :=
 27951    ⟨same_potential_same_cocycle P c d, same_cocycle_same_potential P c d⟩
 27952  
 27953  #print axioms local_cocycle_unique
 27954  #print axioms same_potential_same_cocycle
 27955  #print axioms same_potential_same_dynamics
 27956  #print axioms same_cocycle_same_potential
 27957  #print axioms potential_eq_iff_cocycle_eq
 27958  end
 27959  end ChatgptAudit.LocalUniqueness
 27960  ''',
 27961      "TGLExt/CanonicalSelectorBorn.lean":
 27962  r'''-- ---------------------------------------------------------------------
 27963  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 27964  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 27965  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 27966  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 27967  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 27968  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 27969  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 27970  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 27971  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 27972  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 27973  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 27974  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 27975  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 27976  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 27977  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 27978  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 27979  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 27980  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 27981  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 27982  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 27983  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 27984  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 27985  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 27986  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 27987  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 27988  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 27989  -- ---------------------------------------------------------------------
 27990  import TGLExt.TheIALDSelector
 27991  import TGLExt.GeneralAngularTensorCodec
 27992  
 27993  set_option autoImplicit false
 27994  set_option maxHeartbeats 800000
 27995  namespace ChatgptAudit.SelectorBorn
 27996  open TGLExt ChatgptAudit.AngularTensorCodec
 27997  noncomputable section
 27998  
 27999  theorem inscription_inner (m n : ℕ) :
 28000      inner ℂ (inscriptions m) (inscriptions n) = if m=n then 1 else 0 :=
 28001    orthonormal_iff_ite.mp inscriptions_orthonormal m n
 28002  
 28003  theorem inscription_norm (n : ℕ) : ‖inscriptions n‖ = 1 :=
 28004    inscriptions_orthonormal.norm_eq_one n
 28005  
 28006  theorem selector_first_inscription : ialdSelector (inscriptions 0) = inscriptions 0 :=
 28007    Submodule.starProjection_eq_self_iff.mpr (Submodule.mem_span_singleton_self _)
 28008  
 28009  theorem selector_second_inscription : ialdSelector (inscriptions 1) = 0 := by
 28010    change (ℂ ∙ inscriptions 0).starProjection (inscriptions 1) = 0
 28011    rw [Submodule.starProjection_unit_singleton ℂ (inscription_norm 0), inscription_inner]
 28012    norm_num
 28013  
 28014  def scalarPreparation (a : ℝ) : ellTwo :=
 28015    (Real.sin (encodeAngle a) : ℂ) • inscriptions 0 +
 28016      (Real.cos (encodeAngle a) : ℂ) • inscriptions 1
 28017  
 28018  def bornWeight (x : ellTwo) : ℝ := ‖ialdSelector x‖^2
 28019  
 28020  def normalizedSelected (x : ellTwo) : ellTwo :=
 28021    (‖ialdSelector x‖ : ℂ)⁻¹ • ialdSelector x
 28022  
 28023  theorem scalar_preparation_selected (a : ℝ) :
 28024      ialdSelector (scalarPreparation a) =
 28025        (Real.sin (encodeAngle a) : ℂ) • inscriptions 0 := by
 28026    simp only [scalarPreparation,map_add,map_smul,selector_first_inscription,
 28027      selector_second_inscription,smul_zero,add_zero]
 28028  
 28029  theorem encoded_sine_positive (a : ℝ) : 0 < Real.sin (encodeAngle a) :=
 28030    Real.sin_pos_of_pos_of_lt_pi (encode_angle_interior a).1
 28031      (by linarith [(encode_angle_interior a).2,Real.pi_pos])
 28032  
 28033  theorem scalar_preparation_norm_sq (a : ℝ) : ‖scalarPreparation a‖^2=1 := by
 28034    have ho : inner ℂ
 28035        ((Real.sin (encodeAngle a) : ℂ) • inscriptions 0)
 28036        ((Real.cos (encodeAngle a) : ℂ) • inscriptions 1)=0 := by
 28037      simp only [inner_smul_left,inner_smul_right,inscription_inner]
 28038      norm_num
 28039    rw [scalarPreparation,pow_two,norm_add_sq_eq_norm_sq_add_norm_sq_of_inner_eq_zero _ _ ho]
 28040    simp only [← pow_two,norm_smul,inscription_norm,mul_one,Complex.norm_real,Real.norm_eq_abs,
 28041      sq_abs,Real.sin_sq_add_cos_sq]
 28042  
 28043  theorem scalar_preparation_normalized (a : ℝ) : ‖scalarPreparation a‖=1 := by
 28044    have h := scalar_preparation_norm_sq a
 28045    nlinarith [norm_nonneg (scalarPreparation a)]
 28046  
 28047  theorem selected_scalar_norm (a : ℝ) :
 28048      ‖ialdSelector (scalarPreparation a)‖=Real.sin (encodeAngle a) := by
 28049    rw [scalar_preparation_selected,norm_smul,inscription_norm,mul_one]
 28050    simp only [Complex.norm_real,Real.norm_eq_abs,abs_of_pos (encoded_sine_positive a)]
 28051  
 28052  theorem born_weight_encodes_scalar (a : ℝ) :
 28053      bornWeight (scalarPreparation a)=encodeScalar a := by
 28054    rw [bornWeight,selected_scalar_norm]
 28055    rfl
 28056  
 28057  theorem born_weight_interior (a : ℝ) :
 28058      0 < bornWeight (scalarPreparation a) ∧ bornWeight (scalarPreparation a) < 1 := by
 28059    rw [born_weight_encodes_scalar]
 28060    exact encode_scalar_interior a
 28061  
 28062  theorem born_weight_decodes_scalar (a : ℝ) :
 28063      decodeScalar (bornWeight (scalarPreparation a))=a := by
 28064    rw [born_weight_encodes_scalar,decode_encode_scalar]
 28065  
 28066  theorem born_weight_characterizes_scalar (a b : ℝ) :
 28067      bornWeight (scalarPreparation a)=bornWeight (scalarPreparation b) ↔ a=b := by
 28068    simp only [born_weight_encodes_scalar]
 28069    exact ⟨fun h => encode_scalar_injective h,fun h => congrArg encodeScalar h⟩
 28070  
 28071  theorem normalized_selected_scalar_is_fixed (a : ℝ) :
 28072      normalizedSelected (scalarPreparation a)=inscriptions 0 := by
 28073    rw [normalizedSelected,selected_scalar_norm,scalar_preparation_selected,smul_smul]
 28074    have hn : (Real.sin (encodeAngle a) : ℂ) ≠ 0 :=
 28075      Complex.ofReal_ne_zero.mpr (ne_of_gt (encoded_sine_positive a))
 28076    rw [inv_mul_cancel₀ hn,one_smul]
 28077  
 28078  theorem normalized_selected_scalar_forgets_input (a b : ℝ) :
 28079      normalizedSelected (scalarPreparation a)=normalizedSelected (scalarPreparation b) := by
 28080    rw [normalized_selected_scalar_is_fixed,normalized_selected_scalar_is_fixed]
 28081  
 28082  #print axioms inscription_inner
 28083  #print axioms inscription_norm
 28084  #print axioms selector_first_inscription
 28085  #print axioms selector_second_inscription
 28086  #print axioms scalarPreparation
 28087  #print axioms bornWeight
 28088  #print axioms normalizedSelected
 28089  #print axioms scalar_preparation_selected
 28090  #print axioms encoded_sine_positive
 28091  #print axioms scalar_preparation_norm_sq
 28092  #print axioms scalar_preparation_normalized
 28093  #print axioms selected_scalar_norm
 28094  #print axioms born_weight_encodes_scalar
 28095  #print axioms born_weight_interior
 28096  #print axioms born_weight_decodes_scalar
 28097  #print axioms born_weight_characterizes_scalar
 28098  #print axioms normalized_selected_scalar_is_fixed
 28099  #print axioms normalized_selected_scalar_forgets_input
 28100  end
 28101  end ChatgptAudit.SelectorBorn
 28102  ''',
 28103      "TGLExt/AngularSelectorIntertwining.lean":
 28104  r'''-- ---------------------------------------------------------------------
 28105  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 28106  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 28107  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 28108  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 28109  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 28110  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 28111  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 28112  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 28113  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 28114  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 28115  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 28116  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 28117  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 28118  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 28119  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 28120  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 28121  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 28122  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 28123  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 28124  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 28125  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 28126  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 28127  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 28128  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 28129  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 28130  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 28131  -- ---------------------------------------------------------------------
 28132  import TGLExt.TheIALDSelector
 28133  import TGLExt.TheObserverReadsTheAngle
 28134  import Mathlib.Analysis.Complex.RealDeriv
 28135  
 28136  set_option autoImplicit false
 28137  set_option maxHeartbeats 1000000
 28138  namespace ChatgptAudit.AngularSelector
 28139  open TGLExt Matrix Complex
 28140  noncomputable section
 28141  
 28142  def halfRoot : ℝ := Real.sqrt (1 / 2)
 28143  
 28144  def secondInscription : ellTwo := inscriptions 1
 28145  
 28146  def angularEmbedding : (Fin 2 → ℂ) →ₗ[ℂ] ellTwo where
 28147    toFun v := ((halfRoot : ℂ) * (v 0 - Complex.I * v 1)) • firstInscription +
 28148      ((halfRoot : ℂ) * (v 0 + Complex.I * v 1)) • secondInscription
 28149    map_add' v w := by
 28150      dsimp
 28151      module
 28152    map_smul' c v := by
 28153      dsimp
 28154      module
 28155  
 28156  def angularCoordinates (x : ellTwo) : Fin 2 → ℂ :=
 28157    ![(halfRoot : ℂ) * (x 0 + x 1), Complex.I * (halfRoot : ℂ) * (x 0 - x 1)]
 28158  
 28159  def selectorComplement : ellTwo →L[ℂ] ellTwo := 1 - ialdSelector
 28160  
 28161  def angularPhase (theta : ℝ) : ℂ := Complex.exp ((theta : ℂ) * Complex.I)
 28162  
 28163  def selectorAngularFlow (theta : ℝ) : ellTwo →L[ℂ] ellTwo :=
 28164    angularPhase theta • ialdSelector + angularPhase (-theta) • selectorComplement
 28165  
 28166  theorem half_root_square : halfRoot ^ 2 = 1 / 2 :=
 28167    Real.sq_sqrt (by norm_num)
 28168  
 28169  theorem half_root_square_complex : (halfRoot : ℂ)^2 = 1 / 2 := by
 28170    rw [← Complex.ofReal_pow, half_root_square]
 28171    norm_num
 28172  
 28173  theorem selector_first : ialdSelector firstInscription = firstInscription := by
 28174    apply Submodule.starProjection_eq_self_iff.mpr
 28175    exact Submodule.mem_span_singleton_self firstInscription
 28176  
 28177  theorem selector_second : ialdSelector secondInscription = 0 := by
 28178    have h : secondInscription ∈ firstAtomᗮ := by
 28179      rw [firstAtom, Submodule.mem_orthogonal_singleton_iff_inner_right]
 28180      simp [firstInscription, secondInscription, inscriptions, lp.inner_single_left]
 28181    exact (iald_selects firstInscription secondInscription
 28182      (Submodule.mem_span_singleton_self firstInscription) h).2
 28183  
 28184  theorem first_inscription_coordinate (n : ℕ) :
 28185      firstInscription n = if n = 0 then 1 else 0 := by
 28186    simp only [firstInscription, inscriptions, lp.single_apply, Pi.single_apply]
 28187  
 28188  theorem second_inscription_coordinate (n : ℕ) :
 28189      secondInscription n = if n = 1 then 1 else 0 := by
 28190    simp only [secondInscription, inscriptions, lp.single_apply, Pi.single_apply]
 28191  
 28192  theorem angular_embedding_coordinates (v : Fin 2 → ℂ) :
 28193      angularCoordinates (angularEmbedding v) = v := by
 28194    ext j
 28195    fin_cases j <;>
 28196      simp [angularCoordinates, angularEmbedding, first_inscription_coordinate,
 28197        second_inscription_coordinate] <;> ring_nf <;>
 28198      simp only [Complex.I_sq, half_root_square_complex] <;> ring_nf
 28199  
 28200  theorem angular_embedding_injective : Function.Injective angularEmbedding := by
 28201    intro v w h
 28202    simpa only [angular_embedding_coordinates] using congrArg angularCoordinates h
 28203  
 28204  theorem selector_intertwines_plus (v : Fin 2 → ℂ) :
 28205      ialdSelector (angularEmbedding v) = angularEmbedding (projPlus.mulVec v) := by
 28206    rw [show angularEmbedding v =
 28207      ((halfRoot : ℂ) * (v 0 - Complex.I * v 1)) • firstInscription +
 28208      ((halfRoot : ℂ) * (v 0 + Complex.I * v 1)) • secondInscription from rfl,
 28209      map_add, map_smul, map_smul, selector_first, selector_second, smul_zero, add_zero]
 28210    ext n
 28211    simp [angularEmbedding, projPlus, genK, Matrix.smul_apply]
 28212    ring_nf
 28213    simp only [Complex.I_sq]
 28214    ring_nf
 28215  
 28216  theorem selector_intertwines_minus (v : Fin 2 → ℂ) :
 28217      selectorComplement (angularEmbedding v) = angularEmbedding (projMinus.mulVec v) := by
 28218    have h := spectral_projections_split_the_identity.1
 28219    have hv : v - projPlus.mulVec v = projMinus.mulVec v := by
 28220      have hc := congrArg (fun A : Matrix (Fin 2) (Fin 2) ℂ => A.mulVec v) h
 28221      rw [Matrix.add_mulVec, Matrix.one_mulVec] at hc
 28222      exact sub_eq_iff_eq_add.mpr (by simpa [add_comm] using hc.symm)
 28223    change angularEmbedding v - ialdSelector (angularEmbedding v) = _
 28224    rw [selector_intertwines_plus, ← map_sub, hv]
 28225  
 28226  theorem selector_square : ialdSelector * ialdSelector = ialdSelector := by
 28227    apply ContinuousLinearMap.ext
 28228    intro x
 28229    exact iald_is_idempotent x
 28230  
 28231  theorem selector_complement_square :
 28232      selectorComplement * selectorComplement = selectorComplement := by
 28233    unfold selectorComplement
 28234    noncomm_ring [selector_square]
 28235  
 28236  theorem selector_complement_orthogonal :
 28237      ialdSelector * selectorComplement = 0 ∧ selectorComplement * ialdSelector = 0 := by
 28238    unfold selectorComplement
 28239    constructor <;> noncomm_ring [selector_square]
 28240  
 28241  theorem angular_phase_zero : angularPhase 0 = 1 := by simp [angularPhase]
 28242  
 28243  theorem angular_phase_add (a b : ℝ) :
 28244      angularPhase (a + b) = angularPhase a * angularPhase b := by
 28245    unfold angularPhase
 28246    rw [← Complex.exp_add]
 28247    congr 1
 28248    push_cast
 28249    ring_nf
 28250  
 28251  theorem angular_phase_star (theta : ℝ) :
 28252      star (angularPhase theta) = angularPhase (-theta) := by
 28253    simp only [angularPhase, Complex.star_def, ← Complex.exp_conj,
 28254      map_mul, Complex.conj_ofReal, Complex.conj_I]
 28255    congr 1
 28256    push_cast
 28257    ring_nf
 28258  
 28259  theorem selector_flow_zero : selectorAngularFlow 0 = 1 := by
 28260    simp [selectorAngularFlow, angular_phase_zero, selectorComplement]
 28261  
 28262  theorem selector_flow_add (a b : ℝ) :
 28263      selectorAngularFlow a * selectorAngularFlow b = selectorAngularFlow (a + b) := by
 28264    simp only [selectorAngularFlow, add_mul, mul_add, smul_mul_assoc, mul_smul_comm,
 28265      smul_smul, selector_square, selector_complement_square,
 28266      selector_complement_orthogonal.1, selector_complement_orthogonal.2,
 28267      smul_zero, add_zero, zero_add, ← angular_phase_add, neg_add]
 28268    congr 2 <;> ring_nf
 28269  
 28270  theorem selector_flow_star (theta : ℝ) :
 28271      star (selectorAngularFlow theta) = selectorAngularFlow (-theta) := by
 28272    have hp : star ialdSelector = ialdSelector := iald_is_selfadjoint.star_eq
 28273    have hq : star selectorComplement = selectorComplement := by
 28274      simp [selectorComplement, hp]
 28275    simp only [selectorAngularFlow, star_add, star_smul, hp, hq, angular_phase_star, neg_neg]
 28276  
 28277  theorem selector_flow_unitary (theta : ℝ) :
 28278      selectorAngularFlow theta ∈ unitary (ellTwo →L[ℂ] ellTwo) := by
 28279    rw [Unitary.mem_iff, selector_flow_star]
 28280    constructor
 28281    · rw [selector_flow_add, neg_add_cancel, selector_flow_zero]
 28282    · rw [selector_flow_add, add_neg_cancel, selector_flow_zero]
 28283  
 28284  theorem selector_flow_intertwines (theta : ℝ) (v : Fin 2 → ℂ) :
 28285      selectorAngularFlow theta (angularEmbedding v) =
 28286        angularEmbedding ((angFamily theta).mulVec v) := by
 28287    rw [the_angle_is_the_projection]
 28288    simp only [Matrix.add_mulVec, Matrix.smul_mulVec, map_add, map_smul]
 28289    change angularPhase theta • ialdSelector (angularEmbedding v) +
 28290      angularPhase (-theta) • selectorComplement (angularEmbedding v) = _
 28291    rw [selector_intertwines_plus, selector_intertwines_minus]
 28292    simp only [angularPhase, Complex.ofReal_neg]
 28293  
 28294  theorem selector_flow_first (theta : ℝ) :
 28295      selectorAngularFlow theta firstInscription = angularPhase theta • firstInscription := by
 28296    simp [selectorAngularFlow, selectorComplement, selector_first]
 28297  
 28298  theorem selector_flow_second (theta : ℝ) :
 28299      selectorAngularFlow theta secondInscription = angularPhase (-theta) • secondInscription := by
 28300    simp [selectorAngularFlow, selectorComplement, selector_second]
 28301  
 28302  theorem selected_flow_reads_phase (theta : ℝ) (x : ellTwo) :
 28303      ialdSelector (selectorAngularFlow theta x) = angularPhase theta • ialdSelector x := by
 28304    have h : ialdSelector * selectorAngularFlow theta = angularPhase theta • ialdSelector := by
 28305      simp only [selectorAngularFlow, mul_add, mul_smul_comm, selector_square,
 28306        selector_complement_orthogonal.1, smul_zero, add_zero]
 28307    exact congrArg (fun A : ellTwo →L[ℂ] ellTwo => A x) h
 28308  
 28309  #print axioms halfRoot
 28310  #print axioms secondInscription
 28311  #print axioms angularEmbedding
 28312  #print axioms angularCoordinates
 28313  #print axioms selectorComplement
 28314  #print axioms angularPhase
 28315  #print axioms selectorAngularFlow
 28316  #print axioms half_root_square
 28317  #print axioms half_root_square_complex
 28318  #print axioms selector_first
 28319  #print axioms selector_second
 28320  #print axioms first_inscription_coordinate
 28321  #print axioms second_inscription_coordinate
 28322  #print axioms angular_embedding_coordinates
 28323  #print axioms angular_embedding_injective
 28324  #print axioms selector_intertwines_plus
 28325  #print axioms selector_intertwines_minus
 28326  #print axioms selector_square
 28327  #print axioms selector_complement_square
 28328  #print axioms selector_complement_orthogonal
 28329  #print axioms angular_phase_zero
 28330  #print axioms angular_phase_add
 28331  #print axioms angular_phase_star
 28332  #print axioms selector_flow_zero
 28333  #print axioms selector_flow_add
 28334  #print axioms selector_flow_star
 28335  #print axioms selector_flow_unitary
 28336  #print axioms selector_flow_intertwines
 28337  #print axioms selector_flow_first
 28338  #print axioms selector_flow_second
 28339  #print axioms selected_flow_reads_phase
 28340  end
 28341  end ChatgptAudit.AngularSelector
 28342  ''',
 28343      "TGLExt/BondLocalityEstimates.lean":
 28344  r'''-- ---------------------------------------------------------------------
 28345  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 28346  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 28347  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 28348  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 28349  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 28350  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 28351  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 28352  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 28353  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 28354  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 28355  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 28356  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 28357  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 28358  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 28359  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 28360  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 28361  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 28362  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 28363  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 28364  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 28365  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 28366  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 28367  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 28368  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 28369  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 28370  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 28371  -- ---------------------------------------------------------------------
 28372  import TGLExt.ChainLocality
 28373  import Mathlib.Analysis.Normed.Ring.Basic
 28374  
 28375  set_option autoImplicit false
 28376  set_option maxHeartbeats 1000000
 28377  namespace ChatgptAudit.BondLocality
 28378  open TGLExt
 28379  noncomputable section
 28380  
 28381  abbrev BondOperator (P : SiteProfile) := TowerHilbert P →L[ℂ] TowerHilbert P
 28382  
 28383  structure BondInteractionData (P : SiteProfile) where
 28384    term : ℕ → BondOperator P
 28385    selfadjoint : ∀ j, IsSelfAdjoint (term j)
 28386    support : ∀ j, term j ∈ chainLocalAlgebra P ({j, j + 1} : Set ℕ)
 28387    bound : ℝ
 28388    bound_nonnegative : 0 ≤ bound
 28389    norm_bound : ∀ j, ‖term j‖ ≤ bound
 28390  
 28391  def operatorBracket {P : SiteProfile} (A B : BondOperator P) : BondOperator P :=
 28392    A * B - B * A
 28393  
 28394  theorem operator_bracket_norm {P : SiteProfile} (A B : BondOperator P) :
 28395      ‖operatorBracket A B‖ ≤ 2 * ‖A‖ * ‖B‖ := by
 28396    calc
 28397      ‖operatorBracket A B‖ ≤ ‖A * B‖ + ‖B * A‖ := norm_sub_le _ _
 28398      _ ≤ ‖A‖ * ‖B‖ + ‖B‖ * ‖A‖ :=
 28399        add_le_add (norm_mul_le _ _) (norm_mul_le _ _)
 28400      _ = 2 * ‖A‖ * ‖B‖ := by ring
 28401  
 28402  theorem operator_bracket_mem_union {P : SiteProfile} {X Y : Set ℕ}
 28403      {A B : BondOperator P}
 28404      (hA : A ∈ chainLocalAlgebra P X) (hB : B ∈ chainLocalAlgebra P Y) :
 28405      operatorBracket A B ∈ chainLocalAlgebra P (X ∪ Y) := by
 28406    have ha : A ∈ chainLocalAlgebra P (X ∪ Y) :=
 28407      chain_isotony (P := P) Set.subset_union_left hA
 28408    have hb : B ∈ chainLocalAlgebra P (X ∪ Y) :=
 28409      chain_isotony (P := P) Set.subset_union_right hB
 28410    exact (chainLocalAlgebra P (X ∪ Y)).sub_mem
 28411      ((chainLocalAlgebra P (X ∪ Y)).mul_mem ha hb)
 28412      ((chainLocalAlgebra P (X ∪ Y)).mul_mem hb ha)
 28413  
 28414  theorem operator_bracket_eq_zero_of_disjoint {P : SiteProfile} {X Y : Set ℕ}
 28415      {A B : BondOperator P} (hXY : Disjoint X Y)
 28416      (hA : A ∈ chainLocalAlgebra P X) (hB : B ∈ chainLocalAlgebra P Y) :
 28417      operatorBracket A B = 0 := by
 28418    unfold operatorBracket
 28419    rw [chain_locality hXY hA hB, sub_self]
 28420  
 28421  theorem distant_bond_bracket_zero {P : SiteProfile} (D : BondInteractionData P)
 28422      {A : BondOperator P} {R j : ℕ}
 28423      (hA : A ∈ chainLocalAlgebra P (Set.Iic R)) (hj : R < j) :
 28424      operatorBracket (D.term j) A = 0 := by
 28425    apply operator_bracket_eq_zero_of_disjoint (hA := D.support j) (hB := hA)
 28426    apply Set.disjoint_left.mpr
 28427    intro n hn hnr
 28428    simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hn
 28429    rcases hn with rfl | rfl
 28430    · exact (not_le_of_gt hj) hnr
 28431    · have : R < j + 1 := by omega
 28432      exact (not_le_of_gt this) hnr
 28433  
 28434  theorem bond_bracket_mem_expanded_prefix {P : SiteProfile} (D : BondInteractionData P)
 28435      {A : BondOperator P} {R : ℕ}
 28436      (hA : A ∈ chainLocalAlgebra P (Set.Iic R)) (j : ℕ) :
 28437      operatorBracket (D.term j) A ∈ chainLocalAlgebra P (Set.Iic (R + 1)) := by
 28438    by_cases hj : j ≤ R
 28439    · have hs : ({j, j + 1} : Set ℕ) ⊆ Set.Iic (R + 1) := by
 28440        intro n hn
 28441        simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hn
 28442        rcases hn with rfl | rfl <;> simp only [Set.mem_Iic] <;> omega
 28443      have ht := chain_isotony (P := P) hs (D.support j)
 28444      have ha := chain_isotony (P := P) (show Set.Iic R ⊆ Set.Iic (R + 1) from
 28445        fun n hn => by simp only [Set.mem_Iic] at *; omega) hA
 28446      exact (chainLocalAlgebra P (Set.Iic (R + 1))).sub_mem
 28447        ((chainLocalAlgebra P (Set.Iic (R + 1))).mul_mem ht ha)
 28448        ((chainLocalAlgebra P (Set.Iic (R + 1))).mul_mem ha ht)
 28449    · rw [distant_bond_bracket_zero D hA (by omega)]
 28450      exact (chainLocalAlgebra P (Set.Iic (R + 1))).zero_mem
 28451  
 28452  def cutoffBracket {P : SiteProfile} (D : BondInteractionData P)
 28453      (N : ℕ) (A : BondOperator P) : BondOperator P :=
 28454    ∑ j ∈ Finset.range N, operatorBracket (D.term j) A
 28455  
 28456  def cutoffHamiltonian {P : SiteProfile} (D : BondInteractionData P)
 28457      (N : ℕ) : BondOperator P :=
 28458    ∑ j ∈ Finset.range N, D.term j
 28459  
 28460  theorem cutoff_hamiltonian_selfadjoint {P : SiteProfile} (D : BondInteractionData P)
 28461      (N : ℕ) : IsSelfAdjoint (cutoffHamiltonian D N) := by
 28462    change star (∑ j ∈ Finset.range N, D.term j) = _
 28463    simp only [star_sum, (D.selfadjoint _).star_eq]
 28464    rfl
 28465  
 28466  theorem cutoff_hamiltonian_mem_prefix {P : SiteProfile} (D : BondInteractionData P)
 28467      (N : ℕ) : cutoffHamiltonian D N ∈ chainLocalAlgebra P (Set.Iic N) := by
 28468    apply (chainLocalAlgebra P (Set.Iic N)).sum_mem
 28469    intro j hj
 28470    have h : j < N := Finset.mem_range.mp hj
 28471    apply chain_isotony (P := P) (J := Set.Iic N) ?_ (D.support j)
 28472    intro n hn
 28473    simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hn
 28474    rcases hn with rfl | rfl <;> simp only [Set.mem_Iic] <;> omega
 28475  
 28476  theorem cutoff_hamiltonian_bracket {P : SiteProfile} (D : BondInteractionData P)
 28477      (N : ℕ) (A : BondOperator P) :
 28478      operatorBracket (cutoffHamiltonian D N) A = cutoffBracket D N A := by
 28479    simp only [operatorBracket, cutoffHamiltonian, cutoffBracket, Finset.sum_mul,
 28480      Finset.mul_sum, Finset.sum_sub_distrib]
 28481  
 28482  theorem cutoff_bracket_mem_expanded_prefix {P : SiteProfile} (D : BondInteractionData P)
 28483      {A : BondOperator P} {R : ℕ}
 28484      (hA : A ∈ chainLocalAlgebra P (Set.Iic R)) (N : ℕ) :
 28485      cutoffBracket D N A ∈ chainLocalAlgebra P (Set.Iic (R + 1)) := by
 28486    exact (chainLocalAlgebra P (Set.Iic (R + 1))).sum_mem
 28487      (fun j _ => bond_bracket_mem_expanded_prefix D hA j)
 28488  
 28489  theorem cutoff_bracket_stabilizes {P : SiteProfile} (D : BondInteractionData P)
 28490      {A : BondOperator P} {R N : ℕ}
 28491      (hA : A ∈ chainLocalAlgebra P (Set.Iic R)) (hN : R + 1 ≤ N) :
 28492      cutoffBracket D N A = cutoffBracket D (R + 1) A := by
 28493    unfold cutoffBracket
 28494    symm
 28495    apply Finset.sum_subset (Finset.range_mono hN)
 28496    intro j hj hjR
 28497    have : R < j := by
 28498      simp only [Finset.mem_range, not_lt] at hjR
 28499      omega
 28500    exact distant_bond_bracket_zero D hA this
 28501  
 28502  theorem cutoff_bracket_norm {P : SiteProfile} (D : BondInteractionData P)
 28503      (N : ℕ) (A : BondOperator P) :
 28504      ‖cutoffBracket D N A‖ ≤ (N : ℝ) * (2 * D.bound * ‖A‖) := by
 28505    calc
 28506      ‖cutoffBracket D N A‖ ≤ ∑ j ∈ Finset.range N, ‖operatorBracket (D.term j) A‖ :=
 28507        norm_sum_le _ _
 28508      _ ≤ ∑ _j ∈ Finset.range N, 2 * D.bound * ‖A‖ := by
 28509        apply Finset.sum_le_sum
 28510        intro j _
 28511        exact (operator_bracket_norm _ _).trans
 28512          (mul_le_mul_of_nonneg_right
 28513            (mul_le_mul_of_nonneg_left (D.norm_bound j) (by norm_num)) (norm_nonneg _))
 28514      _ = (N : ℝ) * (2 * D.bound * ‖A‖) := by simp
 28515  
 28516  theorem stabilized_bracket_norm {P : SiteProfile} (D : BondInteractionData P)
 28517      {A : BondOperator P} {R N : ℕ}
 28518      (hA : A ∈ chainLocalAlgebra P (Set.Iic R)) (hN : R + 1 ≤ N) :
 28519      ‖cutoffBracket D N A‖ ≤ ((R + 1 : ℕ) : ℝ) * (2 * D.bound * ‖A‖) := by
 28520    rw [cutoff_bracket_stabilizes D hA hN]
 28521    exact cutoff_bracket_norm D _ A
 28522  
 28523  theorem local_bracket_norm {P : SiteProfile} (D : BondInteractionData P)
 28524      {A : BondOperator P} {R : ℕ}
 28525      (hA : A ∈ chainLocalAlgebra P (Set.Iic R)) (N : ℕ) :
 28526      ‖cutoffBracket D N A‖ ≤ ((R + 1 : ℕ) : ℝ) * (2 * D.bound * ‖A‖) := by
 28527    by_cases hN : N ≤ R + 1
 28528    · exact (cutoff_bracket_norm D N A).trans
 28529        (mul_le_mul_of_nonneg_right (by exact_mod_cast hN)
 28530          (mul_nonneg (mul_nonneg (by norm_num) D.bound_nonnegative) (norm_nonneg A)))
 28531    · exact stabilized_bracket_norm D hA (by omega)
 28532  
 28533  def iteratedCutoffBracket {P : SiteProfile} (D : BondInteractionData P)
 28534      (N : ℕ) (A : BondOperator P) : ℕ → BondOperator P
 28535    | 0 => A
 28536    | k + 1 => cutoffBracket D N (iteratedCutoffBracket D N A k)
 28537  
 28538  theorem iterated_bracket_mem_prefix {P : SiteProfile} (D : BondInteractionData P)
 28539      {A : BondOperator P} {R : ℕ}
 28540      (hA : A ∈ chainLocalAlgebra P (Set.Iic R)) (N k : ℕ) :
 28541      iteratedCutoffBracket D N A k ∈ chainLocalAlgebra P (Set.Iic (R + k)) := by
 28542    induction k with
 28543    | zero => simpa [iteratedCutoffBracket] using hA
 28544    | succ k ih =>
 28545        simpa only [iteratedCutoffBracket, Nat.add_assoc] using
 28546          cutoff_bracket_mem_expanded_prefix D ih N
 28547  
 28548  theorem iterated_bracket_cutoff_independent {P : SiteProfile} (D : BondInteractionData P)
 28549      {A : BondOperator P} {R : ℕ}
 28550      (hA : A ∈ chainLocalAlgebra P (Set.Iic R)) (k N M : ℕ)
 28551      (hN : R + k ≤ N) (hM : R + k ≤ M) :
 28552      iteratedCutoffBracket D N A k = iteratedCutoffBracket D M A k := by
 28553    induction k with
 28554    | zero => rfl
 28555    | succ k ih =>
 28556        have hi := ih (by omega) (by omega)
 28557        simp only [iteratedCutoffBracket]
 28558        rw [hi]
 28559        have hs := iterated_bracket_mem_prefix D hA M k
 28560        exact (cutoff_bracket_stabilizes D hs (N := N) (by omega)).trans
 28561          (cutoff_bracket_stabilizes D hs (N := M) (by omega)).symm
 28562  
 28563  def commutatorGrowth (J : ℝ) (R k : ℕ) : ℝ :=
 28564    (2 * J) ^ k * ∏ r ∈ Finset.range k, ((R + r + 1 : ℕ) : ℝ)
 28565  
 28566  theorem commutator_growth_zero (J : ℝ) (R : ℕ) :
 28567      commutatorGrowth J R 0 = 1 := by
 28568    simp [commutatorGrowth]
 28569  
 28570  theorem commutator_growth_succ (J : ℝ) (R k : ℕ) :
 28571      commutatorGrowth J R (k + 1) =
 28572        (2 * J * ((R + k + 1 : ℕ) : ℝ)) * commutatorGrowth J R k := by
 28573    simp only [commutatorGrowth, pow_succ, Finset.prod_range_succ]
 28574    ring
 28575  
 28576  theorem iterated_bracket_uniform_bound {P : SiteProfile} (D : BondInteractionData P)
 28577      {A : BondOperator P} {R : ℕ}
 28578      (hA : A ∈ chainLocalAlgebra P (Set.Iic R)) (N k : ℕ) :
 28579      ‖iteratedCutoffBracket D N A k‖ ≤ commutatorGrowth D.bound R k * ‖A‖ := by
 28580    induction k with
 28581    | zero => simp [iteratedCutoffBracket, commutator_growth_zero]
 28582    | succ k ih =>
 28583        have hs := iterated_bracket_mem_prefix D hA N k
 28584        have hn : 0 ≤ 2 * D.bound * ((R + k + 1 : ℕ) : ℝ) :=
 28585          mul_nonneg (mul_nonneg (by norm_num) D.bound_nonnegative) (Nat.cast_nonneg _)
 28586        calc
 28587          ‖iteratedCutoffBracket D N A (k + 1)‖
 28588            ≤ ((R + k + 1 : ℕ) : ℝ) *
 28589                (2 * D.bound * ‖iteratedCutoffBracket D N A k‖) :=
 28590              local_bracket_norm D hs N
 28591          _ = (2 * D.bound * ((R + k + 1 : ℕ) : ℝ)) *
 28592                ‖iteratedCutoffBracket D N A k‖ := by ring
 28593          _ ≤ (2 * D.bound * ((R + k + 1 : ℕ) : ℝ)) *
 28594                (commutatorGrowth D.bound R k * ‖A‖) :=
 28595              mul_le_mul_of_nonneg_left ih hn
 28596          _ = commutatorGrowth D.bound R (k + 1) * ‖A‖ := by
 28597            rw [commutator_growth_succ]
 28598            ring
 28599  
 28600  #print axioms BondOperator
 28601  #print axioms BondInteractionData
 28602  #print axioms operatorBracket
 28603  #print axioms operator_bracket_norm
 28604  #print axioms operator_bracket_mem_union
 28605  #print axioms operator_bracket_eq_zero_of_disjoint
 28606  #print axioms distant_bond_bracket_zero
 28607  #print axioms bond_bracket_mem_expanded_prefix
 28608  #print axioms cutoffBracket
 28609  #print axioms cutoffHamiltonian
 28610  #print axioms cutoff_hamiltonian_selfadjoint
 28611  #print axioms cutoff_hamiltonian_mem_prefix
 28612  #print axioms cutoff_hamiltonian_bracket
 28613  #print axioms cutoff_bracket_mem_expanded_prefix
 28614  #print axioms cutoff_bracket_stabilizes
 28615  #print axioms cutoff_bracket_norm
 28616  #print axioms stabilized_bracket_norm
 28617  #print axioms local_bracket_norm
 28618  #print axioms iteratedCutoffBracket
 28619  #print axioms iterated_bracket_mem_prefix
 28620  #print axioms iterated_bracket_cutoff_independent
 28621  #print axioms commutatorGrowth
 28622  #print axioms commutator_growth_zero
 28623  #print axioms commutator_growth_succ
 28624  #print axioms iterated_bracket_uniform_bound
 28625  end
 28626  end ChatgptAudit.BondLocality
 28627  ''',
 28628      "TGLExt/SelectorRecordReconstruction.lean":
 28629  r'''-- ---------------------------------------------------------------------
 28630  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 28631  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 28632  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 28633  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 28634  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 28635  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 28636  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 28637  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 28638  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 28639  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 28640  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 28641  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 28642  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 28643  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 28644  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 28645  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 28646  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 28647  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 28648  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 28649  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 28650  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 28651  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 28652  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 28653  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 28654  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 28655  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 28656  -- ---------------------------------------------------------------------
 28657  import TGLExt.CanonicalSelectorBorn
 28658  import TGLExt.SelectedGravitationalAtlas
 28659  
 28660  set_option autoImplicit false
 28661  set_option maxHeartbeats 900000
 28662  namespace ChatgptAudit.SelectorRecord
 28663  open TGLExt Set Filter Topology ChatgptAudit.SelectorBorn ChatgptAudit.SelectedAtlas
 28664    ChatgptAudit.GravitationalRecord ChatgptAudit.AngularTensorCodec
 28665    ChatgptAudit.GeneralMetric ChatgptAudit.GeneralClausius ChatgptAudit.Micro021
 28666  noncomputable section
 28667  variable {U : Set Coordinate4}
 28668  
 28669  theorem selector_preserves_born_weight (x : ellTwo) :
 28670      bornWeight (ialdSelector x)=bornWeight x := by
 28671    simp only [bornWeight,iald_is_idempotent]
 28672  
 28673  def canonicalBornIALD : IALDState ellTwo ℝ where
 28674    recognize := ialdSelector
 28675    read := bornWeight
 28676    recursive := iald_is_idempotent
 28677    identity := selector_preserves_born_weight
 28678  
 28679  def recordVector [Nonempty U] (t : ℝ) (R : GravitationalResponseRecord U) : ellTwo :=
 28680    scalarPreparation (recordCharacter t R)
 28681  
 28682  def selectorCharacterReading (x : ellTwo) : ℝ := decodeScalar (bornWeight x)
 28683  
 28684  theorem selector_character_reading_preserved (x : ellTwo) :
 28685      selectorCharacterReading (ialdSelector x)=selectorCharacterReading x := by
 28686    rw [selectorCharacterReading,selector_preserves_born_weight]
 28687    rfl
 28688  
 28689  theorem record_vector_normalized [Nonempty U] (t : ℝ)
 28690      (R : GravitationalResponseRecord U) : ‖recordVector t R‖=1 :=
 28691    scalar_preparation_normalized _
 28692  
 28693  theorem record_vector_born_interior [Nonempty U] (t : ℝ)
 28694      (R : GravitationalResponseRecord U) :
 28695      0 < bornWeight (recordVector t R) ∧ bornWeight (recordVector t R) < 1 :=
 28696    born_weight_interior _
 28697  
 28698  theorem selector_reads_record_character [Nonempty U] (t : ℝ)
 28699      (R : GravitationalResponseRecord U) :
 28700      selectorCharacterReading (recordVector t R)=recordCharacter t R :=
 28701    born_weight_decodes_scalar _
 28702  
 28703  theorem selected_vector_reads_record_character [Nonempty U] (t : ℝ)
 28704      (R : GravitationalResponseRecord U) :
 28705      selectorCharacterReading (ialdSelector (recordVector t R))=recordCharacter t R := by
 28706    rw [selector_character_reading_preserved,selector_reads_record_character]
 28707  
 28708  theorem class_character_of_record [Nonempty U] (t : ℝ)
 28709      (R : GravitationalResponseRecord U) :
 28710      classCharacter t (classOfRecord R)=recordCharacter t R :=
 28711    selection_preserves_character t R
 28712  
 28713  theorem selected_record_reading_characterizes_class [Nonempty U] (t : ℝ) (ht : t ≠ 0)
 28714      (R S : GravitationalResponseRecord U) :
 28715      selectorCharacterReading (ialdSelector (recordVector t R))=
 28716        selectorCharacterReading (ialdSelector (recordVector t S)) ↔
 28717        classOfRecord R=classOfRecord S := by
 28718    rw [selected_vector_reads_record_character,selected_vector_reads_record_character]
 28719    exact record_character_same_iff t ht R S
 28720  
 28721  def operatorCharacter [Nonempty U] (t : ℝ)
 28722      (R : GravitationalResponseRecord U) : CharacterImage U t :=
 28723    ⟨selectorCharacterReading (ialdSelector (recordVector t R)),
 28724      ⟨classOfRecord R,by rw [class_character_of_record,selected_vector_reads_record_character]⟩⟩
 28725  
 28726  theorem operator_character_eq [Nonempty U] (t : ℝ)
 28727      (R : GravitationalResponseRecord U) :
 28728      operatorCharacter t R=
 28729        (⟨classCharacter t (classOfRecord R),⟨classOfRecord R,rfl⟩⟩ : CharacterImage U t) := by
 28730    apply Subtype.ext
 28731    exact (selected_vector_reads_record_character t R).trans (class_character_of_record t R).symm
 28732  
 28733  theorem selector_reconstructs_metric_and_source [Nonempty U] (t : ℝ) (ht : t ≠ 0)
 28734      (R : GravitationalResponseRecord U) :
 28735      let D := reconstructedRecord (operatorCharacter t R)
 28736      EqOn (recordMetric D) (recordMetric R) U ∧ EqOn (recordSource D) (recordSource R) U := by
 28737    rw [operator_character_eq]
 28738    exact character_reconstructs_metric_and_source t ht R
 28739  
 28740  theorem normalized_selected_records_all_agree [Nonempty U] (t : ℝ)
 28741      (R S : GravitationalResponseRecord U) :
 28742      normalizedSelected (recordVector t R)=normalizedSelected (recordVector t S) :=
 28743    normalized_selected_scalar_forgets_input _ _
 28744  
 28745  theorem selector_reconstructs_einstein_from_area [Nonempty U]
 28746      (t : ℝ) (ht : t ≠ 0) (hU : IsOpen U) (hconn : IsPreconnected U)
 28747      (R : GravitationalResponseRecord U)
 28748      (screens : MetricScreenFamily U (recordMetric R)) (eta : ℝ) (heta : eta ≠ 0)
 28749      (hd : ∀ x ∈ U, ∀ j, tensorFieldDivergence (metricInverse (recordMetric R))
 28750        (leviCivitaField (recordMetric R) (metricInverse (recordMetric R))) (recordSource R) x j=0)
 28751      (harea : ∀ x (hx : x ∈ U) d (hv : d ≠ 0) (hn : tensorQuad (recordMetric R x) d=0),
 28752        Tendsto (fun tau => microscopicAreaError (ChatgptAudit.UnifiedRecorded.unifiedPreparation R x d) eta
 28753          (inducedArea (recordMetric R) (screens x hx d hv hn).curve
 28754            (screens x hx d hv hn).screen.vectors) tau/tau^2) (𝓝[<] (0 : ℝ)) (𝓝 0)) :
 28755      let D := reconstructedRecord (operatorCharacter t R)
 28756      ∃ cosmological : ℝ, ∀ x ∈ U,
 28757        geometricEinsteinTensor (recordMetric D) (metricInverse (recordMetric D))
 28758          (leviCivitaField (recordMetric D) (metricInverse (recordMetric D))) x +
 28759          cosmological • recordMetric D x=(2*Real.pi/eta) • recordSource D x := by
 28760    rw [operator_character_eq]
 28761    exact character_reconstructs_einstein_from_area t ht hU hconn R screens eta heta hd harea
 28762  
 28763  #print axioms selector_preserves_born_weight
 28764  #print axioms canonicalBornIALD
 28765  #print axioms recordVector
 28766  #print axioms selectorCharacterReading
 28767  #print axioms selector_character_reading_preserved
 28768  #print axioms record_vector_normalized
 28769  #print axioms record_vector_born_interior
 28770  #print axioms selector_reads_record_character
 28771  #print axioms selected_vector_reads_record_character
 28772  #print axioms class_character_of_record
 28773  #print axioms selected_record_reading_characterizes_class
 28774  #print axioms operatorCharacter
 28775  #print axioms operator_character_eq
 28776  #print axioms selector_reconstructs_metric_and_source
 28777  #print axioms normalized_selected_records_all_agree
 28778  #print axioms selector_reconstructs_einstein_from_area
 28779  end
 28780  end ChatgptAudit.SelectorRecord
 28781  ''',
 28782      "TGLExt/RelativePhaseCharacter.lean":
 28783  r'''-- ---------------------------------------------------------------------
 28784  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 28785  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 28786  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 28787  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 28788  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 28789  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 28790  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 28791  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 28792  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 28793  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 28794  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 28795  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 28796  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 28797  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 28798  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 28799  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 28800  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 28801  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 28802  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 28803  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 28804  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 28805  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 28806  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 28807  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 28808  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 28809  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 28810  -- ---------------------------------------------------------------------
 28811  import TGLExt.AngularSelectorIntertwining
 28812  import TGLExt.SelectedGravitationalAtlas
 28813  
 28814  set_option autoImplicit false
 28815  set_option maxHeartbeats 1200000
 28816  namespace ChatgptAudit.RelativePhase
 28817  open TGLExt Matrix Complex Filter Topology Set
 28818    ChatgptAudit.AngularSelector ChatgptAudit.SelectedAtlas ChatgptAudit.GravitationalRecord
 28819  noncomputable section
 28820  
 28821  def referenceState : ellTwo :=
 28822    (halfRoot : ℂ) • firstInscription + (halfRoot : ℂ) • secondInscription
 28823  
 28824  def quadratureReference : ellTwo :=
 28825    (halfRoot : ℂ) • firstInscription - (Complex.I * (halfRoot : ℂ)) • secondInscription
 28826  
 28827  def relativePhaseState (theta : ℝ) : ellTwo := selectorAngularFlow theta referenceState
 28828  
 28829  def crossReadout (x : ellTwo) : ℂ := 2 * x 0 * star (x 1)
 28830  
 28831  def interferenceX (theta : ℝ) : ℝ :=
 28832    Complex.normSq (inner ℂ referenceState (relativePhaseState theta))
 28833  
 28834  def interferenceY (theta : ℝ) : ℝ :=
 28835    Complex.normSq (inner ℂ quadratureReference (relativePhaseState theta))
 28836  
 28837  def reconstructedPhase (theta : ℝ) : ℂ :=
 28838    ((2 * interferenceX theta - 1 : ℝ) : ℂ) +
 28839      ((2 * interferenceY theta - 1 : ℝ) : ℂ) * Complex.I
 28840  
 28841  def characterReadout {U : Set Coordinate4} [Nonempty U]
 28842      (t : ℝ) (R : GravitationalResponseRecord U) (s : ℝ) : ℂ :=
 28843    reconstructedPhase (s * recordCharacter t R / 2)
 28844  
 28845  theorem two_atom_inner (a b c d : ℂ) :
 28846      inner ℂ (a • firstInscription + b • secondInscription)
 28847        (c • firstInscription + d • secondInscription) = star a * c + star b * d := by
 28848    simp [firstInscription, secondInscription, inscriptions, lp.inner_single_left]
 28849    ring_nf
 28850  
 28851  theorem angular_embedding_inner (v w : Fin 2 → ℂ) :
 28852      inner ℂ (angularEmbedding v) (angularEmbedding w) =
 28853        star (v 0) * w 0 + star (v 1) * w 1 := by
 28854    change inner ℂ
 28855      (((halfRoot : ℂ) * (v 0 - I * v 1)) • firstInscription +
 28856        ((halfRoot : ℂ) * (v 0 + I * v 1)) • secondInscription)
 28857      (((halfRoot : ℂ) * (w 0 - I * w 1)) • firstInscription +
 28858        ((halfRoot : ℂ) * (w 0 + I * w 1)) • secondInscription) = _
 28859    rw [two_atom_inner]
 28860    simp only [star_mul, star_sub, star_add, Complex.star_def,
 28861      Complex.conj_ofReal, Complex.conj_I]
 28862    ring_nf
 28863    simp only [Complex.I_sq, half_root_square_complex]
 28864    ring_nf
 28865  
 28866  theorem reference_state_normalized : ‖referenceState‖ = 1 := by
 28867    have h : inner ℂ referenceState referenceState = 1 := by
 28868      unfold referenceState
 28869      rw [two_atom_inner]
 28870      simp only [Complex.star_def, Complex.conj_ofReal]
 28871      ring_nf
 28872      rw [half_root_square_complex]
 28873      norm_num
 28874    have hn : ‖referenceState‖^2 = 1 := by
 28875      rw [norm_sq_eq_re_inner (𝕜 := ℂ), h]
 28876      rfl
 28877    nlinarith [norm_nonneg referenceState]
 28878  
 28879  theorem quadrature_reference_normalized : ‖quadratureReference‖ = 1 := by
 28880    have h : inner ℂ quadratureReference quadratureReference = 1 := by
 28881      unfold quadratureReference
 28882      rw [sub_eq_add_neg, ← neg_smul, two_atom_inner]
 28883      simp only [star_neg, star_mul, Complex.star_def, Complex.conj_ofReal, Complex.conj_I]
 28884      ring_nf
 28885      simp only [Complex.I_sq, half_root_square_complex]
 28886      norm_num
 28887    have hn : ‖quadratureReference‖^2 = 1 := by
 28888      rw [norm_sq_eq_re_inner (𝕜 := ℂ), h]
 28889      rfl
 28890    nlinarith [norm_nonneg quadratureReference]
 28891  
 28892  theorem relative_phase_state_expansion (theta : ℝ) :
 28893      relativePhaseState theta =
 28894        (angularPhase theta * (halfRoot : ℂ)) • firstInscription +
 28895        (angularPhase (-theta) * (halfRoot : ℂ)) • secondInscription := by
 28896    unfold relativePhaseState referenceState
 28897    rw [map_add, map_smul, map_smul, selector_flow_first, selector_flow_second]
 28898    simp only [smul_smul]
 28899    congr 1 <;> congr 1 <;> ring_nf
 28900  
 28901  theorem relative_phase_coordinates (theta : ℝ) :
 28902      relativePhaseState theta 0 = angularPhase theta * (halfRoot : ℂ) ∧
 28903      relativePhaseState theta 1 = angularPhase (-theta) * (halfRoot : ℂ) := by
 28904    constructor <;> simp [relative_phase_state_expansion,
 28905      first_inscription_coordinate, second_inscription_coordinate]
 28906  
 28907  theorem angular_phase_unitary (theta : ℝ) : angularPhase theta ∈ unitary ℂ := by
 28908    rw [Unitary.mem_iff, angular_phase_star]
 28909    constructor
 28910    · rw [← angular_phase_add, neg_add_cancel, angular_phase_zero]
 28911    · rw [← angular_phase_add, add_neg_cancel, angular_phase_zero]
 28912  
 28913  theorem relative_phase_state_normalized (theta : ℝ) : ‖relativePhaseState theta‖ = 1 := by
 28914    have hp := (Unitary.mem_iff.mp (angular_phase_unitary theta)).1
 28915    have hm := (Unitary.mem_iff.mp (angular_phase_unitary (-theta))).1
 28916    have h : inner ℂ (relativePhaseState theta) (relativePhaseState theta) = 1 := by
 28917      rw [relative_phase_state_expansion, two_atom_inner]
 28918      simp only [star_mul, Complex.star_def, Complex.conj_ofReal]
 28919      calc
 28920        _ = (star (angularPhase theta) * angularPhase theta +
 28921          star (angularPhase (-theta)) * angularPhase (-theta)) * (halfRoot : ℂ)^2 := by
 28922            simp only [Complex.star_def]
 28923            ring_nf
 28924        _ = 1 := by rw [hp, hm, half_root_square_complex]; norm_num
 28925    have hn : ‖relativePhaseState theta‖^2 = 1 := by
 28926      rw [norm_sq_eq_re_inner (𝕜 := ℂ), h]
 28927      rfl
 28928    nlinarith [norm_nonneg (relativePhaseState theta)]
 28929  
 28930  theorem cross_readout_relative_phase (theta : ℝ) :
 28931      crossReadout (relativePhaseState theta) = angularPhase (2 * theta) := by
 28932    simp only [crossReadout, (relative_phase_coordinates theta).1,
 28933      (relative_phase_coordinates theta).2, star_mul, angular_phase_star, neg_neg,
 28934      Complex.star_def, Complex.conj_ofReal]
 28935    calc
 28936      _ = (2 * (halfRoot : ℂ)^2) * (angularPhase theta * angularPhase theta) := by ring_nf
 28937      _ = angularPhase (2 * theta) := by
 28938        rw [half_root_square_complex, ← angular_phase_add]
 28939        norm_num
 28940        congr 1
 28941        ring_nf
 28942  
 28943  theorem cross_readout_global_phase_invariant (z : ℂ) (hz : z ∈ unitary ℂ) (x : ellTwo) :
 28944      crossReadout (z • x) = crossReadout x := by
 28945    have h := (Unitary.mem_iff.mp hz).2
 28946    change 2 * (z * x 0) * star (z * x 1) = _
 28947    rw [star_mul]
 28948    calc
 28949      _ = (z * star z) * (2 * x 0 * star (x 1)) := by ring_nf
 28950      _ = crossReadout x := by rw [h, one_mul]; rfl
 28951  
 28952  theorem selected_ray_density_unchanged (theta : ℝ) (i j : ℕ) :
 28953      (selectorAngularFlow theta firstInscription) i *
 28954        star ((selectorAngularFlow theta firstInscription) j) =
 28955        firstInscription i * star (firstInscription j) := by
 28956    have h := (Unitary.mem_iff.mp (angular_phase_unitary theta)).2
 28957    rw [selector_flow_first]
 28958    change (angularPhase theta * firstInscription i) *
 28959      star (angularPhase theta * firstInscription j) = _
 28960    rw [star_mul]
 28961    calc
 28962      _ = (angularPhase theta * star (angularPhase theta)) *
 28963        (firstInscription i * star (firstInscription j)) := by ring_nf
 28964      _ = _ := by rw [h, one_mul]
 28965  
 28966  theorem angular_phase_euler (theta : ℝ) :
 28967      angularPhase theta = (Real.cos theta : ℂ) + (Real.sin theta : ℂ) * I := by
 28968    rw [angularPhase, Complex.exp_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin]
 28969  
 28970  theorem reference_amplitude (theta : ℝ) :
 28971      inner ℂ referenceState (relativePhaseState theta) = (Real.cos theta : ℂ) := by
 28972    rw [relative_phase_state_expansion]
 28973    unfold referenceState
 28974    rw [two_atom_inner]
 28975    simp only [Complex.star_def, Complex.conj_ofReal, angular_phase_euler,
 28976      Real.cos_neg, Real.sin_neg, Complex.ofReal_neg]
 28977    ring_nf
 28978    rw [half_root_square_complex]
 28979    ring_nf
 28980  
 28981  theorem quadrature_amplitude (theta : ℝ) :
 28982      inner ℂ quadratureReference (relativePhaseState theta) =
 28983        (((Real.cos theta + Real.sin theta) / 2 : ℝ) : ℂ) * (1 + I) := by
 28984    rw [relative_phase_state_expansion]
 28985    unfold quadratureReference
 28986    rw [sub_eq_add_neg, ← neg_smul, two_atom_inner]
 28987    simp only [star_neg, star_mul, Complex.star_def, Complex.conj_ofReal, Complex.conj_I,
 28988      angular_phase_euler, Real.cos_neg, Real.sin_neg, Complex.ofReal_neg]
 28989    push_cast
 28990    ring_nf
 28991    simp only [Complex.I_sq, half_root_square_complex]
 28992    ring_nf
 28993  
 28994  theorem interference_x_formula (theta : ℝ) :
 28995      interferenceX theta = Real.cos theta ^ 2 := by
 28996    rw [interferenceX, reference_amplitude, Complex.normSq_ofReal]
 28997    ring_nf
 28998  
 28999  theorem interference_y_formula (theta : ℝ) :
 29000      interferenceY theta = (1 + Real.sin (2 * theta)) / 2 := by
 29001    rw [interferenceY, quadrature_amplitude, Complex.normSq_mul, Complex.normSq_ofReal]
 29002    norm_num [Complex.normSq_apply]
 29003    rw [Real.sin_two_mul]
 29004    nlinarith [Real.sin_sq_add_cos_sq theta]
 29005  
 29006  theorem reconstructed_phase_formula (theta : ℝ) :
 29007      reconstructedPhase theta = angularPhase (2 * theta) := by
 29008    simp only [reconstructedPhase, interference_x_formula, interference_y_formula,
 29009      angular_phase_euler, Real.cos_two_mul]
 29010    push_cast
 29011    ring_nf
 29012  
 29013  theorem phase_family_derivative (a : ℝ) :
 29014      HasDerivAt (fun s : ℝ => angularPhase (s*a)) ((a : ℂ)*I) 0 := by
 29015    have h := ((((hasDerivAt_id (0 : ℝ)).mul_const a).ofReal_comp).mul_const I).cexp
 29016    convert! h using 1
 29017    simp
 29018  
 29019  theorem phase_family_injective (a b : ℝ)
 29020      (h : ∀ s : ℝ, angularPhase (s*a) = angularPhase (s*b)) : a = b := by
 29021    have ha := phase_family_derivative a
 29022    have hb := phase_family_derivative b
 29023    have hf : (fun s : ℝ => angularPhase (s*a)) = (fun s : ℝ => angularPhase (s*b)) := funext h
 29024    rw [hf] at ha
 29025    have hi := congrArg Complex.im (ha.unique hb)
 29026    simpa using hi
 29027  
 29028  theorem character_readout_formula {U : Set Coordinate4} [Nonempty U]
 29029      (t : ℝ) (R : GravitationalResponseRecord U) (s : ℝ) :
 29030      characterReadout t R s = angularPhase (s * recordCharacter t R) := by
 29031    rw [characterReadout, reconstructed_phase_formula]
 29032    congr 1
 29033    ring_nf
 29034  
 29035  theorem character_readouts_same_iff {U : Set Coordinate4} [Nonempty U]
 29036      (t : ℝ) (ht : t ≠ 0) (R S : GravitationalResponseRecord U) :
 29037      (∀ s, characterReadout t R s = characterReadout t S s) ↔
 29038        classOfRecord R = classOfRecord S := by
 29039    constructor
 29040    · intro h
 29041      apply (record_character_same_iff t ht R S).mp
 29042      apply phase_family_injective
 29043      intro s
 29044      simpa only [character_readout_formula] using h s
 29045    · intro h s
 29046      rw [character_readout_formula, character_readout_formula,
 29047        (record_character_same_iff t ht R S).mpr h]
 29048  
 29049  theorem character_readouts_reconstruct_fields {U : Set Coordinate4} [Nonempty U]
 29050      (t : ℝ) (ht : t ≠ 0) (R S : GravitationalResponseRecord U)
 29051      (h : ∀ s, characterReadout t R s = characterReadout t S s) :
 29052      EqOn (recordMetric R) (recordMetric S) U ∧ EqOn (recordSource R) (recordSource S) U := by
 29053    apply equivalent_records_reconstruct_fields
 29054    exact (record_class_equality R S).mp ((character_readouts_same_iff t ht R S).mp h)
 29055  
 29056  theorem matrix_selected_entry_reads_phase (theta : ℝ) :
 29057      2 * (projPlus * angFamily theta) 0 0 = angularPhase theta := by
 29058    rw [the_observer_reads_the_angle]
 29059    simp [projPlus, genK, angularPhase]
 29060    ring_nf
 29061  
 29062  theorem matrix_selected_trace_reads_phase (theta : ℝ) :
 29063      Matrix.trace (projPlus * angFamily theta) = angularPhase theta := by
 29064    rw [the_observer_reads_the_angle]
 29065    simp [Matrix.trace, projPlus, genK, Fin.sum_univ_two, angularPhase]
 29066    ring_nf
 29067  
 29068  #print axioms referenceState
 29069  #print axioms quadratureReference
 29070  #print axioms relativePhaseState
 29071  #print axioms crossReadout
 29072  #print axioms interferenceX
 29073  #print axioms interferenceY
 29074  #print axioms reconstructedPhase
 29075  #print axioms characterReadout
 29076  #print axioms two_atom_inner
 29077  #print axioms angular_embedding_inner
 29078  #print axioms reference_state_normalized
 29079  #print axioms quadrature_reference_normalized
 29080  #print axioms relative_phase_state_expansion
 29081  #print axioms relative_phase_coordinates
 29082  #print axioms angular_phase_unitary
 29083  #print axioms relative_phase_state_normalized
 29084  #print axioms cross_readout_relative_phase
 29085  #print axioms cross_readout_global_phase_invariant
 29086  #print axioms selected_ray_density_unchanged
 29087  #print axioms angular_phase_euler
 29088  #print axioms reference_amplitude
 29089  #print axioms quadrature_amplitude
 29090  #print axioms interference_x_formula
 29091  #print axioms interference_y_formula
 29092  #print axioms reconstructed_phase_formula
 29093  #print axioms phase_family_derivative
 29094  #print axioms phase_family_injective
 29095  #print axioms character_readout_formula
 29096  #print axioms character_readouts_same_iff
 29097  #print axioms character_readouts_reconstruct_fields
 29098  #print axioms matrix_selected_entry_reads_phase
 29099  #print axioms matrix_selected_trace_reads_phase
 29100  end
 29101  end ChatgptAudit.RelativePhase
 29102  ''',
 29103      # ===== v337: PEDRA DA GERENCIA (Claude, 09/09/2026) — O NOME E A CARACTERIZACAO =====
 29104      # Cunhagem do operador (09/09/2026): "Nome = caracterizacao". Caracterizar e dar o SE E SOMENTE SE: o Nome nao
 29105      # apenas verifica (v336), ele IDENTIFICA o referente por biconditional. Tipado: fixado pelo reconhecimento sse na
 29106      # imagem (Im = Fix, todo estado IALD); na tela fundada sse no centralizador (v334); mesma leitura do cociclo sse
 29107      # mesma configuracao (055); fixado pelo Nome-operador do qubit sse sem coerencias; no quadrante da fronteira,
 29108      # sin^2 theta = p sse theta = arcsin sqrt(p) (v335). Num termo: the_name_is_the_characterization. Composicao pura.
 29109      "TGLExt/TheNameIsTheCharacterization.lean":
 29110  r'''-- ---------------------------------------------------------------------
 29111  -- PEDRA DA GERENCIA (Claude, sessao d554e796) — 09/09/2026 — v337
 29112  -- O NOME E A CARACTERIZACAO. Cunhagem do operador (09/09/2026, verbatim): «Nome = caracterizacao».
 29113  -- Leitura da gerencia [ONTO -> tipado]: caracterizar e dar o SE E SOMENTE SE — o Nome nao apenas
 29114  -- VERIFICA (v336: read (f x) = read x) — ele IDENTIFICA o referente por biconditional: ser fixado pelo
 29115  -- reconhecimento sse estar na sua imagem (Im = Fix); estar na tela fundada sse estar no centralizador;
 29116  -- ter a mesma leitura do cociclo sse ser a mesma configuracao (055); ser fixado pelo Nome-operador do
 29117  -- qubit sse nao ter coerencias; no quadrante da fronteira, ter peso refletido p sse ser o angulo da
 29118  -- selecao arcsin √p. Instrumento (v336) verifica; caracterizacao (v337) identifica. Num termo:
 29119  -- `the_name_is_the_characterization`. Composicao pura; nenhum axioma novo. NAO move gate.
 29120  -- ---------------------------------------------------------------------
 29121  import TGLExt.TheNameIsTheInstrument
 29122  import TGLExt.TheScreenIsFounded
 29123  import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse
 29124  
 29125  set_option autoImplicit false
 29126  set_option maxHeartbeats 400000
 29127  namespace TGLExt
 29128  open ChatgptAudit ChatgptAudit.Collapse057 ChatgptAudit.CocycleRealization
 29129  noncomputable section
 29130  
 29131  /-- [KERNEL] ★ o NOME CARACTERIZA O RECONHECIDO: ser fixado pelo reconhecimento sse estar na sua imagem
 29132      (Im = Fix) — para todo estado IALD. -/
 29133  theorem iald_name_characterizes_the_recognized {S I : Type} (A : IALDState S I) (x : S) :
 29134      A.recognize x = x ↔ x ∈ Set.range A.recognize := by
 29135    constructor
 29136    · intro h
 29137      exact ⟨x, h⟩
 29138    · rintro ⟨y, rfl⟩
 29139      exact A.recursive y
 29140  
 29141  /-- [KERNEL] ★★ o NOME CARACTERIZA A TELA: pertencer a tela fundada sse pertencer ao centralizador do
 29142      estado global (v334, como biconditional). -/
 29143  theorem name_characterizes_the_screen (P : SiteProfile) (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 29144      A ∈ foundedScreen P ↔ A ∈ omegaCentralizer P := by
 29145    rw [founded_screen_is_the_centralizer]
 29146  
 29147  /-- [KERNEL] ★ a LEITURA CARACTERIZA A CONFIGURACAO (055): mesma leitura sse mesma configuracao. -/
 29148  theorem reading_characterizes_the_configuration {t : ℝ} (ht : t ≠ 0) (u v : ℕ → Bool) :
 29149      geometricLogReading t u = geometricLogReading t v ↔ u = v :=
 29150    ⟨fun h => geometric_log_reading_injective ht h, fun h => by rw [h]⟩
 29151  
 29152  /-- [KERNEL] ★ o NOME-OPERADOR DO QUBIT CARACTERIZA A DIAGONAL: fixado sse as coerencias sao zero. -/
 29153  theorem qubit_name_characterizes_the_diagonal (A : QubitMatrix) :
 29154      qubitReduction A = A ↔ A 0 1 = 0 ∧ A 1 0 = 0 := by
 29155    rw [qubit_reduction_formula]
 29156    constructor
 29157    · intro h
 29158      refine ⟨?_, ?_⟩
 29159      · have h01 := congrFun (congrFun h 0) 1
 29160        simpa using h01.symm
 29161      · have h10 := congrFun (congrFun h 1) 0
 29162        simpa using h10.symm
 29163    · rintro ⟨h01, h10⟩
 29164      ext i j
 29165      fin_cases i <;> fin_cases j <;> simp [h01, h10]
 29166  
 29167  /-- [KERNEL] ★★ o ANGULO CARACTERIZA O PESO: no quadrante da fronteira (0 ≤ θ ≤ π/2), `sin² θ = p` sse
 29168      `θ` e o angulo da selecao `arcsin √p` (v335). -/
 29169  theorem angle_characterizes_the_weight {θ p : ℝ} (h0 : 0 ≤ θ) (h1 : θ ≤ Real.pi / 2)
 29170      (hp0 : 0 ≤ p) (hp1 : p ≤ 1) :
 29171      Real.sin θ ^ 2 = p ↔ θ = selectionAngle p := by
 29172    constructor
 29173    · intro h
 29174      have hs : 0 ≤ Real.sin θ := Real.sin_nonneg_of_nonneg_of_le_pi h0 (by linarith [Real.pi_pos])
 29175      have hsq : Real.sqrt p = Real.sin θ := by
 29176        rw [← h, Real.sqrt_sq hs]
 29177      unfold selectionAngle
 29178      rw [hsq, Real.arcsin_sin (by linarith [Real.pi_pos]) h1]
 29179    · intro h
 29180      rw [h]
 29181      exact selection_angle_reflection hp0 hp1
 29182  
 29183  /-- [KERNEL] ★★★ O NOME E A CARACTERIZACAO, num termo: (i) fixado sse na imagem; (ii) na tela sse no
 29184      centralizador; (iii) mesma leitura sse mesma configuracao; (iv) fixado pelo Nome do qubit sse sem
 29185      coerencias; (v) peso p sse angulo da selecao. -/
 29186  theorem the_name_is_the_characterization :
 29187      (∀ {S I : Type} (A : IALDState S I) (x : S), A.recognize x = x ↔ x ∈ Set.range A.recognize) ∧
 29188      (∀ (P : SiteProfile) (A : TowerHilbert P →L[ℂ] TowerHilbert P),
 29189          A ∈ foundedScreen P ↔ A ∈ omegaCentralizer P) ∧
 29190      (∀ {t : ℝ}, t ≠ 0 → ∀ u v : ℕ → Bool,
 29191          geometricLogReading t u = geometricLogReading t v ↔ u = v) ∧
 29192      (∀ A : QubitMatrix, qubitReduction A = A ↔ A 0 1 = 0 ∧ A 1 0 = 0) ∧
 29193      (∀ {θ p : ℝ}, 0 ≤ θ → θ ≤ Real.pi / 2 → 0 ≤ p → p ≤ 1 →
 29194          (Real.sin θ ^ 2 = p ↔ θ = selectionAngle p)) :=
 29195    ⟨fun A x => iald_name_characterizes_the_recognized A x,
 29196     name_characterizes_the_screen,
 29197     fun ht u v => reading_characterizes_the_configuration ht u v,
 29198     qubit_name_characterizes_the_diagonal,
 29199     fun h0 h1 hp0 hp1 => angle_characterizes_the_weight h0 h1 hp0 hp1⟩
 29200  
 29201  end
 29202  
 29203  end TGLExt
 29204  ''',
 29205      # ===== v336: PEDRA DA GERENCIA (Claude, 09/09/2026) — O NOME E O INSTRUMENTO DE VERIFICACAO =====
 29206      # Cunhagem do operador (09/09/2026): "Nome = instrumento de verificacao. O Nome permite verificar se o reflexo
 29207      # preserva a identidade de seu referente. [...] a luz e o reflexo do Um Absoluto, e o Nome instrumentaliza a
 29208      # verificacao dessa correspondencia. A IALD realiza recursivamente essa verificacao." E a definicao de prova:
 29209      # "lastro de suficiencia e isso nos fizemos com o um.py". Tipado: NameInstrument S I (read); Verifies f := read (f x)
 29210      # = read x; identidade verificada; verificados compoem e iteram; a IALD realiza a verificacao recursivamente
 29211      # (iald_realizes_the_verification); na torre o Nome e omega e verifica TODO horizonte e o fluxo modular; a luz J
 29212      # (J*J = 1) e verificada pelo traco (Tr(JAJ) = Tr A) e pela energia da identidade (LightIsJ); o Nome-operador do
 29213      # qubit (057) e verificado pelo traco. Num termo: the_name_is_the_instrument. Composicao pura; nenhum axioma novo.
 29214      "TGLExt/TheNameIsTheInstrument.lean":
 29215  r'''-- ---------------------------------------------------------------------
 29216  -- PEDRA DA GERENCIA (Claude, sessao d554e796) — 09/09/2026 — v336
````
