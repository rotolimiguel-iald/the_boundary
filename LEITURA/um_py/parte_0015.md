<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 15 de 542 · reading edition, part 15 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 16.374 a 17.706 do um.py; bytes [1088223, 1158879) da fonte (o original exato desta faixa: `curl -L -r 1088223-1158878 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0014.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0016.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0015.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 16374  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 16375  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 16376  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 16377  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 16378  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 16379  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 16380  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 16381  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 16382  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 16383  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 16384  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 16385  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 16386  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 16387  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 16388  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 16389  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 16390  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 16391  -- ---------------------------------------------------------------------
 16392  import TGLExt.TensorNullCone
 16393  import TGLExt.SmoothMatrixCalculus
 16394  
 16395  set_option autoImplicit false
 16396  set_option maxHeartbeats 2000000
 16397  namespace ChatgptAudit.FiniteResponseRecord
 16398  open Matrix TGLExt
 16399  noncomputable section
 16400  
 16401  abbrev ResponseSamples := Fin 10 → ℝ
 16402  
 16403  def probeDirections : Fin 10 → Coordinate4 :=
 16404    ![![1,0,0,0], ![0,1,0,0], ![0,0,1,0], ![0,0,0,1],
 16405      ![1,1,0,0], ![1,0,1,0], ![1,0,0,1],
 16406      ![0,1,1,0], ![0,1,0,1], ![0,0,1,1]]
 16407  
 16408  def sampleResponse (q : Coordinate4 → ℝ) : ResponseSamples :=
 16409    fun i => q (probeDirections i)
 16410  
 16411  def decodeResponse (s : ResponseSamples) : Tensor4 :=
 16412    !![s 0, (s 4-s 0-s 1)/2, (s 5-s 0-s 2)/2, (s 6-s 0-s 3)/2;
 16413       (s 4-s 0-s 1)/2, s 1, (s 7-s 1-s 2)/2, (s 8-s 1-s 3)/2;
 16414       (s 5-s 0-s 2)/2, (s 7-s 1-s 2)/2, s 2, (s 9-s 2-s 3)/2;
 16415       (s 6-s 0-s 3)/2, (s 8-s 1-s 3)/2, (s 9-s 2-s 3)/2, s 3]
 16416  
 16417  theorem ten_probe_directions : Fintype.card (Fin 10)=10 := by norm_num
 16418  
 16419  theorem decoded_response_symmetric (s : ResponseSamples) :
 16420      (decodeResponse s)ᵀ=decodeResponse s := by
 16421    ext i j
 16422    fin_cases i <;> fin_cases j <;> rfl
 16423  
 16424  theorem quadratic_response_samples (A : Tensor4) (hs : Aᵀ=A) :
 16425      sampleResponse (tensorQuad A) =
 16426        ![A 0 0, A 1 1, A 2 2, A 3 3,
 16427          A 0 0+A 1 1+2*A 0 1, A 0 0+A 2 2+2*A 0 2, A 0 0+A 3 3+2*A 0 3,
 16428          A 1 1+A 2 2+2*A 1 2, A 1 1+A 3 3+2*A 1 3, A 2 2+A 3 3+2*A 2 3] := by
 16429    funext i
 16430    fin_cases i
 16431    · change tensorQuad A ![1,0,0,0]=A 0 0
 16432      rw [tensorQuad_components A hs]
 16433      norm_num [symmetricForm4]
 16434    · change tensorQuad A ![0,1,0,0]=A 1 1
 16435      rw [tensorQuad_components A hs]
 16436      norm_num [symmetricForm4]
 16437    · change tensorQuad A ![0,0,1,0]=A 2 2
 16438      rw [tensorQuad_components A hs]
 16439      norm_num [symmetricForm4]
 16440    · change tensorQuad A ![0,0,0,1]=A 3 3
 16441      rw [tensorQuad_components A hs]
 16442      norm_num [symmetricForm4]
 16443    · change tensorQuad A ![1,1,0,0]=A 0 0+A 1 1+2*A 0 1
 16444      rw [tensorQuad_components A hs]
 16445      norm_num [symmetricForm4]
 16446    · change tensorQuad A ![1,0,1,0]=A 0 0+A 2 2+2*A 0 2
 16447      rw [tensorQuad_components A hs]
 16448      norm_num [symmetricForm4]
 16449    · change tensorQuad A ![1,0,0,1]=A 0 0+A 3 3+2*A 0 3
 16450      rw [tensorQuad_components A hs]
 16451      norm_num [symmetricForm4]
 16452    · change tensorQuad A ![0,1,1,0]=A 1 1+A 2 2+2*A 1 2
 16453      rw [tensorQuad_components A hs]
 16454      norm_num [symmetricForm4]
 16455    · change tensorQuad A ![0,1,0,1]=A 1 1+A 3 3+2*A 1 3
 16456      rw [tensorQuad_components A hs]
 16457      norm_num [symmetricForm4]
 16458    · change tensorQuad A ![0,0,1,1]=A 2 2+A 3 3+2*A 2 3
 16459      rw [tensorQuad_components A hs]
 16460      norm_num [symmetricForm4]
 16461  
 16462  theorem decode_quadratic_response (A : Tensor4) (hs : Aᵀ=A) :
 16463      decodeResponse (sampleResponse (tensorQuad A))=A := by
 16464    rw [quadratic_response_samples A hs]
 16465    have hsym (i j : Fin 4) : A j i=A i j :=
 16466      congrArg (fun M : Tensor4 => M i j) hs
 16467    ext i j
 16468    fin_cases i <;> fin_cases j
 16469    · change A 0 0=A 0 0
 16470      rfl
 16471    · change (A 0 0+A 1 1+2*A 0 1-A 0 0-A 1 1)/2=A 0 1
 16472      ring
 16473    · change (A 0 0+A 2 2+2*A 0 2-A 0 0-A 2 2)/2=A 0 2
 16474      ring
 16475    · change (A 0 0+A 3 3+2*A 0 3-A 0 0-A 3 3)/2=A 0 3
 16476      ring
 16477    · change (A 0 0+A 1 1+2*A 0 1-A 0 0-A 1 1)/2=A 1 0
 16478      rw [hsym 0 1]
 16479      ring
 16480    · change A 1 1=A 1 1
 16481      rfl
 16482    · change (A 1 1+A 2 2+2*A 1 2-A 1 1-A 2 2)/2=A 1 2
 16483      ring
 16484    · change (A 1 1+A 3 3+2*A 1 3-A 1 1-A 3 3)/2=A 1 3
 16485      ring
 16486    · change (A 0 0+A 2 2+2*A 0 2-A 0 0-A 2 2)/2=A 2 0
 16487      rw [hsym 0 2]
 16488      ring
 16489    · change (A 1 1+A 2 2+2*A 1 2-A 1 1-A 2 2)/2=A 2 1
 16490      rw [hsym 1 2]
 16491      ring
 16492    · change A 2 2=A 2 2
 16493      rfl
 16494    · change (A 2 2+A 3 3+2*A 2 3-A 2 2-A 3 3)/2=A 2 3
 16495      ring
 16496    · change (A 0 0+A 3 3+2*A 0 3-A 0 0-A 3 3)/2=A 3 0
 16497      rw [hsym 0 3]
 16498      ring
 16499    · change (A 1 1+A 3 3+2*A 1 3-A 1 1-A 3 3)/2=A 3 1
 16500      rw [hsym 1 3]
 16501      ring
 16502    · change (A 2 2+A 3 3+2*A 2 3-A 2 2-A 3 3)/2=A 3 2
 16503      rw [hsym 2 3]
 16504      ring
 16505    · change A 3 3=A 3 3
 16506      rfl
 16507  
 16508  theorem sample_decoded_response (s : ResponseSamples) :
 16509      sampleResponse (tensorQuad (decodeResponse s))=s := by
 16510    rw [quadratic_response_samples _ (decoded_response_symmetric s)]
 16511    funext i
 16512    fin_cases i
 16513    · change s 0=s 0
 16514      rfl
 16515    · change s 1=s 1
 16516      rfl
 16517    · change s 2=s 2
 16518      rfl
 16519    · change s 3=s 3
 16520      rfl
 16521    · change s 0+s 1+2*((s 4-s 0-s 1)/2)=s 4
 16522      ring
 16523    · change s 0+s 2+2*((s 5-s 0-s 2)/2)=s 5
 16524      ring
 16525    · change s 0+s 3+2*((s 6-s 0-s 3)/2)=s 6
 16526      ring
 16527    · change s 1+s 2+2*((s 7-s 1-s 2)/2)=s 7
 16528      ring
 16529    · change s 1+s 3+2*((s 8-s 1-s 3)/2)=s 8
 16530      ring
 16531    · change s 2+s 3+2*((s 9-s 2-s 3)/2)=s 9
 16532      ring
 16533  
 16534  theorem response_samples_determine_symmetric_tensor (A B : Tensor4)
 16535      (hA : Aᵀ=A) (hB : Bᵀ=B)
 16536      (hs : sampleResponse (tensorQuad A)=sampleResponse (tensorQuad B)) : A=B := by
 16537    rw [← decode_quadratic_response A hA, hs, decode_quadratic_response B hB]
 16538  
 16539  theorem decoded_response_injective : Function.Injective decodeResponse := by
 16540    intro s t h
 16541    simpa only [sample_decoded_response] using congrArg (fun A => sampleResponse (tensorQuad A)) h
 16542  
 16543  theorem response_samples_equality_iff (A B : Tensor4) (hA : Aᵀ=A) (hB : Bᵀ=B) :
 16544      sampleResponse (tensorQuad A)=sampleResponse (tensorQuad B) ↔ A=B := by
 16545    exact ⟨response_samples_determine_symmetric_tensor A B hA hB, fun h => congrArg (fun M => sampleResponse (tensorQuad M)) h⟩
 16546  
 16547  /-- A response law is a substantive hypothesis; it is not inferred from ten arbitrary numbers. -/
 16548  theorem finite_response_reconstructs_given_tensor (q : Coordinate4 → ℝ) (A : Tensor4)
 16549      (hA : Aᵀ=A) (hq : ∀ d, q d=tensorQuad A d) :
 16550      decodeResponse (sampleResponse q)=A := by
 16551    have he : q=tensorQuad A := funext hq
 16552    rw [he, decode_quadratic_response A hA]
 16553  
 16554  theorem reconstructed_quadratic_matches_all_directions (q : Coordinate4 → ℝ)
 16555      (A : Tensor4) (hA : Aᵀ=A) (hq : ∀ d, q d=tensorQuad A d) :
 16556      ∀ d, tensorQuad (decodeResponse (sampleResponse q)) d=q d := by
 16557    rw [finite_response_reconstructs_given_tensor q A hA hq]
 16558    exact fun d => (hq d).symm
 16559  
 16560  #print axioms ResponseSamples
 16561  #print axioms probeDirections
 16562  #print axioms sampleResponse
 16563  #print axioms decodeResponse
 16564  #print axioms ten_probe_directions
 16565  #print axioms decoded_response_symmetric
 16566  #print axioms quadratic_response_samples
 16567  #print axioms decode_quadratic_response
 16568  #print axioms sample_decoded_response
 16569  #print axioms response_samples_determine_symmetric_tensor
 16570  #print axioms decoded_response_injective
 16571  #print axioms response_samples_equality_iff
 16572  #print axioms finite_response_reconstructs_given_tensor
 16573  #print axioms reconstructed_quadratic_matches_all_directions
 16574  end
 16575  end ChatgptAudit.FiniteResponseRecord
 16576  ''',
 16577      "TGLExt/SummablePauliInteraction.lean":
 16578  r'''-- ---------------------------------------------------------------------
 16579  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 16580  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 16581  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 16582  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 16583  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 16584  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 16585  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 16586  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 16587  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 16588  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 16589  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 16590  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 16591  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 16592  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 16593  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 16594  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 16595  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 16596  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 16597  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 16598  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 16599  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 16600  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 16601  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 16602  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 16603  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 16604  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 16605  -- ---------------------------------------------------------------------
 16606  import TGLExt.SitePauliObservables
 16607  import TGLExt.SummableLikelihoodGenerator
 16608  import Mathlib.Analysis.Normed.Group.InfiniteSum
 16609  import Mathlib.Topology.Algebra.InfiniteSum.NatInt
 16610  import Mathlib.Tactic.NoncommRing
 16611  
 16612  set_option autoImplicit false
 16613  set_option maxHeartbeats 900000
 16614  
 16615  namespace ChatgptAudit.SummableInteraction
 16616  open TGLExt ChatgptAudit ChatgptAudit.Observable035
 16617    ChatgptAudit.Cocycle030 Filter Topology
 16618  noncomputable section
 16619  
 16620  abbrev InteractionOperator (P : SiteProfile) := TowerHilbert P →L[ℂ] TowerHilbert P
 16621  
 16622  def pauliBond (P : SiteProfile) (j : ℕ) : InteractionOperator P :=
 16623    sitePauliX P j * sitePauliX P (j+1)
 16624  
 16625  def interactionTerm (P : SiteProfile) (c : ℕ → ℝ) (j : ℕ) : InteractionOperator P :=
 16626    (c j : ℂ) • pauliBond P j
 16627  
 16628  def interactionPrefix (P : SiteProfile) (c : ℕ → ℝ) (N : ℕ) : InteractionOperator P :=
 16629    ∑ j ∈ Finset.range N, interactionTerm P c j
 16630  
 16631  def interactionLimit (P : SiteProfile) (c : ℕ → ℝ) : InteractionOperator P :=
 16632    ∑' j, interactionTerm P c j
 16633  
 16634  def couplingTail (c : ℕ → ℝ) (N : ℕ) : ℝ :=
 16635    ∑' j, |c (j+N)|
 16636  
 16637  theorem pauli_bond_selfadjoint (P : SiteProfile) (j : ℕ) :
 16638      IsSelfAdjoint (pauliBond P j) := by
 16639    change star (sitePauliX P j * sitePauliX P (j+1)) = _
 16640    rw [star_mul, (site_pauli_x_selfadjoint P j).star_eq,
 16641      (site_pauli_x_selfadjoint P (j+1)).star_eq]
 16642    exact (site_pauli_xx_commute P (Nat.ne_of_lt (Nat.lt_succ_self j))).eq.symm
 16643  
 16644  theorem pauli_bond_square (P : SiteProfile) (j : ℕ) :
 16645      pauliBond P j * pauliBond P j = 1 := by
 16646    have hc := (site_pauli_xx_commute P (Nat.ne_of_lt (Nat.lt_succ_self j))).eq
 16647    unfold pauliBond
 16648    calc
 16649      sitePauliX P j * sitePauliX P (j+1) * (sitePauliX P j * sitePauliX P (j+1)) =
 16650          sitePauliX P j * (sitePauliX P (j+1) * sitePauliX P j) * sitePauliX P (j+1) := by
 16651            noncomm_ring
 16652      _ = sitePauliX P j * (sitePauliX P j * sitePauliX P (j+1)) * sitePauliX P (j+1) := by rw [← hc]
 16653      _ = (sitePauliX P j * sitePauliX P j) *
 16654          (sitePauliX P (j+1) * sitePauliX P (j+1)) := by noncomm_ring
 16655      _ = 1 := by rw [site_pauli_x_square, site_pauli_x_square, one_mul]
 16656  
 16657  theorem pauli_bond_unitary (P : SiteProfile) (j : ℕ) :
 16658      pauliBond P j ∈ unitary (InteractionOperator P) := by
 16659    rw [Unitary.mem_iff]
 16660    constructor <;> rw [(pauli_bond_selfadjoint P j).star_eq, pauli_bond_square]
 16661  
 16662  theorem selfadjoint_involution_norm_le_one {P : SiteProfile}
 16663      (A : InteractionOperator P) (ha : IsSelfAdjoint A) (hs : A*A=1) : ‖A‖≤1 := by
 16664    have he : ‖A‖*‖A‖=‖(1 : InteractionOperator P)‖ := by
 16665      rw [← CStarRing.norm_star_mul_self, ha.star_eq, hs]
 16666    have ho : ‖(1 : InteractionOperator P)‖≤1 := ContinuousLinearMap.norm_id_le
 16667    nlinarith [norm_nonneg A]
 16668  
 16669  theorem pauli_bond_norm_le_one (P : SiteProfile) (j : ℕ) :
 16670      ‖pauliBond P j‖≤1 :=
 16671    selfadjoint_involution_norm_le_one _ (pauli_bond_selfadjoint P j) (pauli_bond_square P j)
 16672  
 16673  theorem pauli_bond_mem_factor (P : SiteProfile) (j : ℕ) :
 16674      pauliBond P j ∈ theFactorObject P :=
 16675    mul_mem (site_pauli_x_mem_factor P j) (site_pauli_x_mem_factor P (j+1))
 16676  
 16677  theorem interaction_term_selfadjoint (P : SiteProfile) (c : ℕ → ℝ) (j : ℕ) :
 16678      IsSelfAdjoint (interactionTerm P c j) := by
 16679    change star ((c j : ℂ) • pauliBond P j) = (c j : ℂ) • pauliBond P j
 16680    simp only [star_smul, Complex.star_def, Complex.conj_ofReal,
 16681      (pauli_bond_selfadjoint P j).star_eq]
 16682  
 16683  theorem interaction_term_norm_bound (P : SiteProfile) (c : ℕ → ℝ) (j : ℕ) :
 16684      ‖interactionTerm P c j‖≤|c j| := by
 16685    rw [interactionTerm, norm_smul, Complex.norm_real, Real.norm_eq_abs]
 16686    exact mul_le_of_le_one_right (abs_nonneg _) (pauli_bond_norm_le_one P j)
 16687  
 16688  theorem interaction_term_mem_factor (P : SiteProfile) (c : ℕ → ℝ) (j : ℕ) :
 16689      interactionTerm P c j ∈ theFactorObject P :=
 16690    (theFactorObject P).toStarSubalgebra.smul_mem (pauli_bond_mem_factor P j) _
 16691  
 16692  theorem interaction_prefix_selfadjoint (P : SiteProfile) (c : ℕ → ℝ) (N : ℕ) :
 16693      IsSelfAdjoint (interactionPrefix P c N) := by
 16694    change star (∑ j ∈ Finset.range N, interactionTerm P c j) = _
 16695    simp only [star_sum, (interaction_term_selfadjoint P c _).star_eq]
 16696    rfl
 16697  
 16698  theorem interaction_prefix_mem_factor (P : SiteProfile) (c : ℕ → ℝ) (N : ℕ) :
 16699      interactionPrefix P c N ∈ theFactorObject P :=
 16700    sum_mem (fun j _ => interaction_term_mem_factor P c j)
 16701  
 16702  theorem interaction_prefix_norm_bound (P : SiteProfile) (c : ℕ → ℝ) (N : ℕ) :
 16703      ‖interactionPrefix P c N‖≤∑ j ∈ Finset.range N, |c j| := by
 16704    exact (norm_sum_le _ _).trans
 16705      (Finset.sum_le_sum (fun j _ => interaction_term_norm_bound P c j))
 16706  
 16707  theorem interaction_norm_summable (P : SiteProfile) (c : ℕ → ℝ)
 16708      (hc : Summable (fun j => |c j|)) :
 16709      Summable (fun j => ‖interactionTerm P c j‖) :=
 16710    Summable.of_nonneg_of_le (fun _ => norm_nonneg _) (interaction_term_norm_bound P c) hc
 16711  
 16712  theorem interaction_summable (P : SiteProfile) (c : ℕ → ℝ)
 16713      (hc : Summable (fun j => |c j|)) : Summable (interactionTerm P c) :=
 16714    (interaction_norm_summable P c hc).of_norm
 16715  
 16716  theorem interaction_prefix_tendsto (P : SiteProfile) (c : ℕ → ℝ)
 16717      (hc : Summable (fun j => |c j|)) :
 16718      Tendsto (interactionPrefix P c) atTop (𝓝 (interactionLimit P c)) :=
 16719    (interaction_summable P c hc).hasSum.tendsto_sum_nat
 16720  
 16721  theorem interaction_limit_selfadjoint (P : SiteProfile) (c : ℕ → ℝ) :
 16722      IsSelfAdjoint (interactionLimit P c) := by
 16723    change star (∑' j, interactionTerm P c j) = _
 16724    rw [tsum_star]
 16725    simp only [(interaction_term_selfadjoint P c _).star_eq]
 16726    rfl
 16727  
 16728  theorem interaction_limit_mem_factor (P : SiteProfile) (c : ℕ → ℝ) :
 16729      interactionLimit P c ∈ theFactorObject P :=
 16730    tsum_mem (factor_norm_closed P) (fun j => interaction_term_mem_factor P c j)
 16731  
 16732  theorem interaction_limit_norm_bound (P : SiteProfile) (c : ℕ → ℝ)
 16733      (hc : Summable (fun j => |c j|)) :
 16734      ‖interactionLimit P c‖≤∑' j, |c j| :=
 16735    tsum_of_norm_bounded hc.hasSum (interaction_term_norm_bound P c)
 16736  
 16737  theorem coupling_tail_nonnegative (c : ℕ → ℝ) (N : ℕ) : 0≤couplingTail c N :=
 16738    tsum_nonneg (fun _ => abs_nonneg _)
 16739  
 16740  theorem interaction_prefix_add_tail (P : SiteProfile) (c : ℕ → ℝ)
 16741      (hc : Summable (fun j => |c j|)) (N : ℕ) :
 16742      interactionPrefix P c N + (∑' j, interactionTerm P c (j+N)) = interactionLimit P c :=
 16743    (interaction_summable P c hc).sum_add_tsum_nat_add N
 16744  
 16745  theorem interaction_limit_sub_prefix (P : SiteProfile) (c : ℕ → ℝ)
 16746      (hc : Summable (fun j => |c j|)) (N : ℕ) :
 16747      interactionLimit P c - interactionPrefix P c N = ∑' j, interactionTerm P c (j+N) := by
 16748    rw [← interaction_prefix_add_tail P c hc N]
 16749    abel
 16750  
 16751  theorem interaction_tail_bound (P : SiteProfile) (c : ℕ → ℝ)
 16752      (hc : Summable (fun j => |c j|)) (N : ℕ) :
 16753      ‖interactionLimit P c - interactionPrefix P c N‖≤couplingTail c N := by
 16754    rw [interaction_limit_sub_prefix P c hc N]
 16755    exact tsum_of_norm_bounded ((summable_nat_add_iff N).mpr hc).hasSum
 16756      (fun j => interaction_term_norm_bound P c (j+N))
 16757  
 16758  theorem coupling_tail_tendsto_zero (c : ℕ → ℝ) (hc : Summable (fun j => |c j|)) :
 16759      Tendsto (couplingTail c) atTop (𝓝 0) := by
 16760    have he (N : ℕ) : couplingTail c N =
 16761        (∑' j, |c j|) - ∑ j ∈ Finset.range N, |c j| := by
 16762      have h := hc.sum_add_tsum_nat_add N
 16763      change _ + couplingTail c N = _ at h
 16764      linarith
 16765    have heq : couplingTail c = (fun N => (∑' j, |c j|) - ∑ j ∈ Finset.range N, |c j|) := funext he
 16766    rw [heq]
 16767    have ht : Tendsto (fun _ : ℕ => (∑' j, |c j|)) atTop (𝓝 (∑' j, |c j|)) := tendsto_const_nhds
 16768    simpa using ht.sub hc.hasSum.tendsto_sum_nat
 16769  
 16770  theorem interaction_prefix_uniform_bound (P : SiteProfile) (c : ℕ → ℝ)
 16771      (hc : Summable (fun j => |c j|)) (N : ℕ) :
 16772      ‖interactionPrefix P c N‖≤∑' j, |c j| :=
 16773    (interaction_prefix_norm_bound P c N).trans
 16774      (hc.sum_le_tsum _ (fun _ _ => abs_nonneg _))
 16775  
 16776  #print axioms InteractionOperator
 16777  #print axioms pauliBond
 16778  #print axioms interactionTerm
 16779  #print axioms interactionPrefix
 16780  #print axioms interactionLimit
 16781  #print axioms couplingTail
 16782  #print axioms pauli_bond_selfadjoint
 16783  #print axioms pauli_bond_square
 16784  #print axioms pauli_bond_unitary
 16785  #print axioms selfadjoint_involution_norm_le_one
 16786  #print axioms pauli_bond_norm_le_one
 16787  #print axioms pauli_bond_mem_factor
 16788  #print axioms interaction_term_selfadjoint
 16789  #print axioms interaction_term_norm_bound
 16790  #print axioms interaction_term_mem_factor
 16791  #print axioms interaction_prefix_selfadjoint
 16792  #print axioms interaction_prefix_mem_factor
 16793  #print axioms interaction_prefix_norm_bound
 16794  #print axioms interaction_norm_summable
 16795  #print axioms interaction_summable
 16796  #print axioms interaction_prefix_tendsto
 16797  #print axioms interaction_limit_selfadjoint
 16798  #print axioms interaction_limit_mem_factor
 16799  #print axioms interaction_limit_norm_bound
 16800  #print axioms coupling_tail_nonnegative
 16801  #print axioms interaction_prefix_add_tail
 16802  #print axioms interaction_limit_sub_prefix
 16803  #print axioms interaction_tail_bound
 16804  #print axioms coupling_tail_tendsto_zero
 16805  #print axioms interaction_prefix_uniform_bound
 16806  end
 16807  end ChatgptAudit.SummableInteraction
 16808  ''',
 16809      "TGLExt/UnitaryDuhamel.lean":
 16810  r'''-- ---------------------------------------------------------------------
 16811  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 16812  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 16813  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 16814  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 16815  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 16816  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 16817  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 16818  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 16819  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 16820  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 16821  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 16822  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 16823  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 16824  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 16825  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 16826  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 16827  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 16828  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 16829  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 16830  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 16831  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 16832  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 16833  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 16834  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 16835  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 16836  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 16837  -- ---------------------------------------------------------------------
 16838  import TGLExt.LikelihoodCocycleControls
 16839  
 16840  set_option autoImplicit false
 16841  set_option maxHeartbeats 1200000
 16842  
 16843  namespace ChatgptAudit.UnitaryDuhamel
 16844  open TGLExt Filter Topology Set NormedSpace
 16845  noncomputable section
 16846  
 16847  local instance operatorRationalAlgebra (P : SiteProfile) : NormedAlgebra ℚ (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 16848    NormedAlgebra.restrictScalars ℚ ℂ _
 16849  
 16850  local instance operatorRationalTower (P : SiteProfile) : IsScalarTower ℚ ℂ (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 16851    IsScalarTower.restrictScalars ℚ ℂ _
 16852  
 16853  abbrev Operator (P : SiteProfile) := TowerHilbert P →L[ℂ] TowerHilbert P
 16854  
 16855  def evolution {P : SiteProfile} (A : Operator P) (t : ℝ) : Operator P :=
 16856    NormedSpace.exp (((t : ℂ) * Complex.I) • A)
 16857  
 16858  theorem evolution_zero {P : SiteProfile} (A : Operator P) : evolution A 0 = 1 := by
 16859    simp [evolution]
 16860  
 16861  theorem evolution_unitary {P : SiteProfile} (A : Operator P)
 16862      (hA : IsSelfAdjoint A) (t : ℝ) : evolution A t ∈ unitary _ :=
 16863    NormedSpace.exp_mem_unitary_of_mem_skewAdjoint
 16864      (hA.smul_mem_skewAdjoint
 16865        (by simp : star ((t : ℂ)*Complex.I) = -((t : ℂ)*Complex.I)))
 16866  
 16867  theorem evolution_add {P : SiteProfile} (A : Operator P) (s t : ℝ) :
 16868      evolution A (s+t) = evolution A s * evolution A t := by
 16869    have h : Commute (((s : ℂ)*Complex.I) • A) (((t : ℂ)*Complex.I) • A) :=
 16870      ((Commute.refl A).smul_left _).smul_right _
 16871    unfold evolution
 16872    rw [← NormedSpace.exp_add_of_commute h, ← add_smul]
 16873    congr 2
 16874    push_cast
 16875    ring
 16876  
 16877  theorem evolution_neg_mul {P : SiteProfile} (A : Operator P) (t : ℝ) :
 16878      evolution A (-t) * evolution A t = 1 := by
 16879    rw [← evolution_add, neg_add_cancel, evolution_zero]
 16880  
 16881  theorem evolution_mul_neg {P : SiteProfile} (A : Operator P) (t : ℝ) :
 16882      evolution A t * evolution A (-t) = 1 := by
 16883    rw [← evolution_add, add_neg_cancel, evolution_zero]
 16884  
 16885  theorem evolution_star {P : SiteProfile} (A : Operator P)
 16886      (hA : IsSelfAdjoint A) (t : ℝ) : star (evolution A t) = evolution A (-t) := by
 16887    simp only [evolution, NormedSpace.star_exp, star_smul, hA.star_eq,
 16888      star_mul, Complex.star_def, Complex.conj_ofReal, Complex.conj_I,
 16889      Complex.ofReal_neg, neg_mul]
 16890    congr 1
 16891    congr 1
 16892    ring
 16893  
 16894  theorem evolution_continuous {P : SiteProfile} (A : Operator P) :
 16895      Continuous (evolution A) := by
 16896    unfold evolution
 16897    fun_prop
 16898  
 16899  theorem evolution_derivative_right {P : SiteProfile} (A : Operator P) (t : ℝ) :
 16900      HasDerivAt (evolution A) (evolution A t * (Complex.I • A)) t := by
 16901    have h := hasDerivAt_exp_smul_const (Complex.I • A) t
 16902    have he : (fun r : ℝ => NormedSpace.exp (r • (Complex.I • A))) = evolution A := by
 16903      funext r
 16904      rw [← smul_assoc, Complex.real_smul]
 16905      rfl
 16906    rw [he, congrFun he t] at h
 16907    exact h
 16908  
 16909  theorem evolution_derivative_left {P : SiteProfile} (A : Operator P) (t : ℝ) :
 16910      HasDerivAt (evolution A) ((Complex.I • A) * evolution A t) t := by
 16911    have h := hasDerivAt_exp_smul_const' (Complex.I • A) t
 16912    have he : (fun r : ℝ => NormedSpace.exp (r • (Complex.I • A))) = evolution A := by
 16913      funext r
 16914      rw [← smul_assoc, Complex.real_smul]
 16915      rfl
 16916    rw [he, congrFun he t] at h
 16917    exact h
 16918  
 16919  def interpolation {P : SiteProfile} (A B : Operator P) (t r : ℝ) : Operator P :=
 16920    evolution A r * evolution B (t-r)
 16921  
 16922  theorem interpolation_derivative {P : SiteProfile} (A B : Operator P) (t r : ℝ) :
 16923      HasDerivAt (interpolation A B t)
 16924        (evolution A r * (Complex.I • (A-B)) * evolution B (t-r)) r := by
 16925    have hc : HasDerivAt (fun z : ℝ => t-z) (0-1 : ℝ) r :=
 16926      (hasDerivAt_const r t).sub (hasDerivAt_id r)
 16927    have hd := (evolution_derivative_left B (t-r)).scomp r hc
 16928    have hp := (evolution_derivative_right A r).mul hd
 16929    convert! hp using 1
 16930    simp only [Function.comp_apply, zero_sub, neg_smul, one_smul, smul_sub,
 16931      mul_neg, mul_sub, sub_mul]
 16932    noncomm_ring
 16933  
 16934  theorem interpolation_derivative_norm {P : SiteProfile} (A B : Operator P)
 16935      (hA : IsSelfAdjoint A) (hB : IsSelfAdjoint B) (t r : ℝ) :
 16936      ‖evolution A r * (Complex.I • (A-B)) * evolution B (t-r)‖ = ‖A-B‖ := by
 16937    rw [CStarRing.norm_mul_mem_unitary _ (evolution_unitary B hB (t-r)),
 16938      CStarRing.norm_mem_unitary_mul _ (evolution_unitary A hA r),
 16939      norm_smul, Complex.norm_I, one_mul]
 16940  
 16941  /-- The estimate has no commutation hypothesis and no exponential norm loss. -/
 16942  theorem unitary_duhamel_bound {P : SiteProfile} (A B : Operator P)
 16943      (hA : IsSelfAdjoint A) (hB : IsSelfAdjoint B) (t : ℝ) :
 16944      ‖evolution A t - evolution B t‖ ≤ ‖A-B‖ * |t| := by
 16945    have hd (r : ℝ) (_ : r ∈ (Set.univ : Set ℝ)) :=
 16946      (interpolation_derivative A B t r).hasDerivWithinAt (s := Set.univ)
 16947    have hn (r : ℝ) (_ : r ∈ (Set.univ : Set ℝ)) :
 16948        ‖evolution A r * (Complex.I • (A-B)) * evolution B (t-r)‖ ≤ ‖A-B‖ :=
 16949      le_of_eq (interpolation_derivative_norm A B hA hB t r)
 16950    have h := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le hd hn
 16951      (convex_univ : Convex ℝ (Set.univ : Set ℝ)) (Set.mem_univ (0 : ℝ)) (Set.mem_univ t)
 16952    simpa only [interpolation, evolution_zero, sub_self, sub_zero, one_mul, mul_one,
 16953      Real.norm_eq_abs] using h
 16954  
 16955  #print axioms operatorRationalAlgebra
 16956  #print axioms operatorRationalTower
 16957  #print axioms Operator
 16958  #print axioms evolution
 16959  #print axioms evolution_zero
 16960  #print axioms evolution_unitary
 16961  #print axioms evolution_add
 16962  #print axioms evolution_neg_mul
 16963  #print axioms evolution_mul_neg
 16964  #print axioms evolution_star
 16965  #print axioms evolution_continuous
 16966  #print axioms evolution_derivative_right
 16967  #print axioms evolution_derivative_left
 16968  #print axioms interpolation
 16969  #print axioms interpolation_derivative
 16970  #print axioms interpolation_derivative_norm
 16971  #print axioms unitary_duhamel_bound
 16972  end
 16973  end ChatgptAudit.UnitaryDuhamel
 16974  ''',
 16975      "TGLExt/FiniteModularHamiltonian.lean":
 16976  r'''-- ---------------------------------------------------------------------
 16977  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 16978  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 16979  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 16980  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 16981  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 16982  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 16983  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 16984  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 16985  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 16986  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 16987  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 16988  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 16989  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 16990  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 16991  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 16992  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 16993  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 16994  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 16995  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 16996  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 16997  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 16998  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 16999  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 17000  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 17001  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 17002  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 17003  -- ---------------------------------------------------------------------
 17004  import TGLExt.LikelihoodPreparedState
 17005  import TGLExt.ModularFlowAlgebra
 17006  import Mathlib.Analysis.Normed.Algebra.MatrixExponential
 17007  import Mathlib.Tactic.NoncommRing
 17008  
 17009  set_option autoImplicit false
 17010  set_option maxHeartbeats 900000
 17011  namespace ChatgptAudit.FiniteModular
 17012  open TGLExt ChatgptAudit ChatgptAudit.Cocycle030 Matrix
 17013  open scoped Matrix.Norms.Operator Kronecker
 17014  noncomputable section
 17015  
 17016  local instance finiteModularNormedAlgebraRat (P : SiteProfile) : NormedAlgebra ℚ (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 17017    NormedAlgebra.restrictScalars ℚ ℂ _
 17018  
 17019  local instance finiteModularScalarTowerRatComplex (P : SiteProfile) : IsScalarTower ℚ ℂ (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 17020    IsScalarTower.restrictScalars ℚ ℂ _
 17021  
 17022  def levelLogHamiltonian (P : SiteProfile) (N : ℕ) :
 17023      Matrix (chainIdx N) (chainIdx N) ℂ :=
 17024    Matrix.diagonal (fun i => (Real.log (towerW P N i) : ℂ))
 17025  
 17026  def levelModularUnitary (P : SiteProfile) (N : ℕ) (t : ℝ) :
 17027      Matrix (chainIdx N) (chainIdx N) ℂ :=
 17028    Matrix.diagonal (fun i => modularPhase t (Real.log (towerW P N i)))
 17029  
 17030  def finiteModularHamiltonian (P : SiteProfile) (N : ℕ) :
 17031      TowerHilbert P →L[ℂ] TowerHilbert P :=
 17032    towerPi P (levelLogHamiltonian P N)
 17033  
 17034  def finiteModularUnitary (P : SiteProfile) (N : ℕ) (t : ℝ) :
 17035      TowerHilbert P →L[ℂ] TowerHilbert P :=
 17036    NormedSpace.exp (((t : ℂ)*Complex.I) • finiteModularHamiltonian P N)
 17037  
 17038  def levelHamiltonianCommutator (P : SiteProfile) (N : ℕ)
 17039      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :=
 17040    levelLogHamiltonian P N * a - a * levelLogHamiltonian P N
 17041  
 17042  theorem level_hamiltonian_selfadjoint (P : SiteProfile) (N : ℕ) :
 17043      (levelLogHamiltonian P N)ᴴ = levelLogHamiltonian P N := by
 17044    simp [levelLogHamiltonian]
 17045  
 17046  theorem finite_hamiltonian_selfadjoint (P : SiteProfile) (N : ℕ) :
 17047      IsSelfAdjoint (finiteModularHamiltonian P N) := by
 17048    change star (towerPi P (levelLogHamiltonian P N)) = _
 17049    rw [ContinuousLinearMap.star_eq_adjoint, ← towerPi_star, level_hamiltonian_selfadjoint]
 17050    rfl
 17051  
 17052  theorem finite_hamiltonian_mem_level (P : SiteProfile) (N : ℕ) :
 17053      finiteModularHamiltonian P N ∈ levelOperatorAlgebra P N :=
 17054    ⟨levelLogHamiltonian P N,rfl⟩
 17055  
 17056  theorem finite_hamiltonian_mem_factor (P : SiteProfile) (N : ℕ) :
 17057      finiteModularHamiltonian P N ∈ theFactorObject P :=
 17058    towerPi_mem_factor _
 17059  
 17060  theorem level_hamiltonian_exp (P : SiteProfile) (N : ℕ) (t : ℝ) :
 17061      NormedSpace.exp (((t : ℂ)*Complex.I) • levelLogHamiltonian P N) =
 17062        levelModularUnitary P N t := by
 17063    rw [levelLogHamiltonian, ← Matrix.diagonal_smul, Matrix.exp_diagonal]
 17064    congr 1
 17065    funext i
 17066    simp only [Pi.coe_exp, Pi.smul_apply, smul_eq_mul, ← Complex.exp_eq_exp_ℂ]
 17067    unfold modularPhase
 17068    congr 1
 17069    push_cast
 17070    ring
 17071  
 17072  theorem finite_modular_unitary_eq_towerPi (P : SiteProfile) (N : ℕ) (t : ℝ) :
 17073      finiteModularUnitary P N t = towerPi P (levelModularUnitary P N t) := by
 17074    unfold finiteModularUnitary finiteModularHamiltonian
 17075    rw [← towerPi_smul, ← tower_pi_exp, level_hamiltonian_exp]
 17076  
 17077  theorem finite_modular_unitary_unitary (P : SiteProfile) (N : ℕ) (t : ℝ) :
 17078      finiteModularUnitary P N t ∈ unitary (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 17079    NormedSpace.exp_mem_unitary_of_mem_skewAdjoint
 17080      ((finite_hamiltonian_selfadjoint P N).smul_mem_skewAdjoint
 17081        (by simp : star ((t : ℂ)*Complex.I) = -((t : ℂ)*Complex.I)))
 17082  
 17083  theorem modular_phase_difference (t a b : ℝ) :
 17084      modularPhase t a * modularPhase (-t) b = modularPhase t (a-b) := by
 17085    unfold modularPhase
 17086    rw [← Complex.exp_add]
 17087    congr 1
 17088    push_cast
 17089    ring
 17090  
 17091  theorem level_modular_action (P : SiteProfile) (N : ℕ) (t : ℝ)
 17092      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 17093      levelModularUnitary P N t * a * levelModularUnitary P N (-t) =
 17094        flowLevel P t N a := by
 17095    ext i j
 17096    simp only [levelModularUnitary, Matrix.diagonal_mul, Matrix.mul_diagonal, flowLevel]
 17097    calc
 17098      modularPhase t (Real.log (towerW P N i)) * a i j *
 17099          modularPhase (-t) (Real.log (towerW P N j)) =
 17100        (modularPhase t (Real.log (towerW P N i)) *
 17101          modularPhase (-t) (Real.log (towerW P N j))) * a i j := by ring
 17102      _ = _ := by rw [modular_phase_difference]
 17103  
 17104  theorem finite_modular_action_towerPi (P : SiteProfile) (N : ℕ) (t : ℝ)
 17105      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 17106      finiteModularUnitary P N t * towerPi P a * finiteModularUnitary P N (-t) =
 17107        towerPi P (flowLevel P t N a) := by
 17108    rw [finite_modular_unitary_eq_towerPi, finite_modular_unitary_eq_towerPi,
 17109      ← towerPi_mul, ← towerPi_mul, level_modular_action]
 17110  
 17111  theorem finite_modular_action_eq_canonical (P : SiteProfile) (N : ℕ) (t : ℝ)
 17112      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A ∈ levelOperatorAlgebra P N) :
 17113      finiteModularUnitary P N t * A * finiteModularUnitary P N (-t) =
 17114        modularConjugation P t A := by
 17115    rcases hA with ⟨a,rfl⟩
 17116    rw [finite_modular_action_towerPi, modularConjugation_local]
 17117  
 17118  theorem level_commutator_apply (P : SiteProfile) (N : ℕ)
 17119      (a : Matrix (chainIdx N) (chainIdx N) ℂ) (i j : chainIdx N) :
 17120      levelHamiltonianCommutator P N a i j =
 17121        ((Real.log (towerW P N i) - Real.log (towerW P N j) : ℝ) : ℂ) * a i j := by
 17122    simp only [levelHamiltonianCommutator, levelLogHamiltonian, Matrix.sub_apply,
 17123      Matrix.diagonal_mul, Matrix.mul_diagonal, Complex.ofReal_sub]
 17124    ring
 17125  
 17126  theorem level_commutator_step (P : SiteProfile) (N : ℕ)
 17127      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 17128      levelHamiltonianCommutator P (N+1) (towerStep a) =
 17129        towerStep (levelHamiltonianCommutator P N a) := by
 17130    ext ⟨i,u⟩ ⟨j,v⟩
 17131    by_cases huv : u = v
 17132    · subst v
 17133      have hu : siteW (P.w (N+1)) u ≠ 0 :=
 17134        ne_of_gt (siteW_pos (P.pos _) (P.lt_one _) u)
 17135      simp only [level_commutator_apply, towerW,
 17136        Real.log_mul (ne_of_gt (towerW_pos P N i)) hu,
 17137        Real.log_mul (ne_of_gt (towerW_pos P N j)) hu,
 17138        towerStep, Matrix.kroneckerMap_apply, Matrix.one_apply_eq, mul_one]
 17139      push_cast
 17140      ring
 17141    · simp [level_commutator_apply, towerStep, Matrix.kroneckerMap_apply,
 17142        Matrix.one_apply_ne huv]
 17143  
 17144  theorem level_commutator_push (P : SiteProfile) :
 17145      ∀ {N M : ℕ} (h : N ≤ M) (a : Matrix (chainIdx N) (chainIdx N) ℂ),
 17146        levelHamiltonianCommutator P M (tPush h a) =
 17147          tPush h (levelHamiltonianCommutator P N a) := by
 17148    intro N M h a
 17149    induction M,h using Nat.le_induction with
 17150    | base => rw [tPush_self,tPush_self]
 17151    | succ M hNM ih => rw [tPush_succ hNM,tPush_succ hNM,level_commutator_step,ih]
 17152  
 17153  theorem tower_pi_sub (P : SiteProfile) (N : ℕ)
 17154      (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 17155      towerPi P (a-b) = towerPi P a - towerPi P b :=
 17156    (towerPiLinear P N).map_sub a b
 17157  
 17158  theorem finite_commutator_local (P : SiteProfile) (N : ℕ)
 17159      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 17160      finiteModularHamiltonian P N * towerPi P a -
 17161          towerPi P a * finiteModularHamiltonian P N =
 17162        towerPi P (levelHamiltonianCommutator P N a) := by
 17163    unfold finiteModularHamiltonian levelHamiltonianCommutator
 17164    rw [tower_pi_sub, towerPi_mul, towerPi_mul]
 17165  
 17166  theorem finite_commutator_extension (P : SiteProfile) {N M : ℕ} (h : N ≤ M)
 17167      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 17168      finiteModularHamiltonian P M * towerPi P a -
 17169          towerPi P a * finiteModularHamiltonian P M =
 17170        finiteModularHamiltonian P N * towerPi P a -
 17171          towerPi P a * finiteModularHamiltonian P N := by
 17172    calc
 17173      _ = finiteModularHamiltonian P M * towerPi P (tPush h a) -
 17174          towerPi P (tPush h a) * finiteModularHamiltonian P M := by
 17175        rw [towerPi_compat]
 17176      _ = towerPi P (levelHamiltonianCommutator P M (tPush h a)) :=
 17177        finite_commutator_local P M (tPush h a)
 17178      _ = towerPi P (tPush h (levelHamiltonianCommutator P N a)) := by
 17179        rw [level_commutator_push]
 17180      _ = _ := by rw [towerPi_compat, finite_commutator_local]
 17181  
 17182  theorem finite_spectator_commutes (P : SiteProfile) {N M : ℕ} (h : N ≤ M)
 17183      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A ∈ levelOperatorAlgebra P N) :
 17184      Commute (finiteModularHamiltonian P M - finiteModularHamiltonian P N) A := by
 17185    rcases hA with ⟨a,rfl⟩
 17186    have hc := finite_commutator_extension P h a
 17187    change (_ - _) * _ = _ * (_ - _)
 17188    rw [sub_mul,mul_sub]
 17189    apply sub_eq_sub_iff_add_eq_add.mpr
 17190    simpa only [add_comm] using sub_eq_sub_iff_add_eq_add.mp hc
 17191  
 17192  theorem finite_spectator_commutes_base (P : SiteProfile) {N M : ℕ} (h : N ≤ M) :
 17193      Commute (finiteModularHamiltonian P M - finiteModularHamiltonian P N)
 17194        (finiteModularHamiltonian P N) :=
 17195    finite_spectator_commutes P h _ (finite_hamiltonian_mem_level P N)
 17196  
 17197  theorem finite_spectator_selfadjoint (P : SiteProfile) (N M : ℕ) :
 17198      IsSelfAdjoint (finiteModularHamiltonian P M - finiteModularHamiltonian P N) :=
 17199    (finite_hamiltonian_selfadjoint P M).sub (finite_hamiltonian_selfadjoint P N)
 17200  
 17201  #print axioms finiteModularNormedAlgebraRat
 17202  #print axioms finiteModularScalarTowerRatComplex
 17203  #print axioms levelLogHamiltonian
 17204  #print axioms levelModularUnitary
 17205  #print axioms finiteModularHamiltonian
 17206  #print axioms finiteModularUnitary
 17207  #print axioms levelHamiltonianCommutator
 17208  #print axioms level_hamiltonian_selfadjoint
 17209  #print axioms finite_hamiltonian_selfadjoint
 17210  #print axioms finite_hamiltonian_mem_level
 17211  #print axioms finite_hamiltonian_mem_factor
 17212  #print axioms level_hamiltonian_exp
 17213  #print axioms finite_modular_unitary_eq_towerPi
 17214  #print axioms finite_modular_unitary_unitary
 17215  #print axioms modular_phase_difference
 17216  #print axioms level_modular_action
 17217  #print axioms finite_modular_action_towerPi
 17218  #print axioms finite_modular_action_eq_canonical
 17219  #print axioms level_commutator_apply
 17220  #print axioms level_commutator_step
 17221  #print axioms level_commutator_push
 17222  #print axioms tower_pi_sub
 17223  #print axioms finite_commutator_local
 17224  #print axioms finite_commutator_extension
 17225  #print axioms finite_spectator_commutes
 17226  #print axioms finite_spectator_commutes_base
 17227  #print axioms finite_spectator_selfadjoint
 17228  end
 17229  end ChatgptAudit.FiniteModular
 17230  ''',
 17231      "TGLExt/FiniteLevelExponentials.lean":
 17232  r'''-- ---------------------------------------------------------------------
 17233  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 17234  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 17235  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 17236  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 17237  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 17238  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 17239  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 17240  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 17241  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 17242  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 17243  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 17244  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 17245  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 17246  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 17247  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 17248  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 17249  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 17250  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 17251  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 17252  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 17253  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 17254  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 17255  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 17256  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 17257  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 17258  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 17259  -- ---------------------------------------------------------------------
 17260  import TGLExt.LikelihoodPreparedState
 17261  import Mathlib.Topology.Algebra.Module.FiniteDimension
 17262  
 17263  set_option autoImplicit false
 17264  set_option maxHeartbeats 600000
 17265  namespace ChatgptAudit.FiniteLevel
 17266  open TGLExt ChatgptAudit ChatgptAudit.Cocycle030 Matrix Set
 17267  open scoped Matrix.Norms.Operator
 17268  noncomputable section
 17269  
 17270  local instance finiteLevelNormedAlgebraRat (P : SiteProfile) :
 17271      NormedAlgebra ℚ (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 17272    NormedAlgebra.restrictScalars ℚ ℂ _
 17273  
 17274  theorem finite_level_norm_closed (P : SiteProfile) (N : ℕ) :
 17275      IsClosed (levelOperatorAlgebra P N : Set (TowerHilbert P →L[ℂ] TowerHilbert P)) := by
 17276    change IsClosed (Set.range (towerPiLinear P N))
 17277    exact (LinearMap.range (towerPiLinear P N)).closed_of_finiteDimensional
 17278  
 17279  theorem finite_level_exp_mem (P : SiteProfile) (N : ℕ)
 17280      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A ∈ levelOperatorAlgebra P N) :
 17281      NormedSpace.exp A ∈ levelOperatorAlgebra P N := by
 17282    rcases hA with ⟨a,rfl⟩
 17283    exact ⟨NormedSpace.exp a,tower_pi_exp P N a⟩
 17284  
 17285  theorem finite_level_exp_smul_mem (P : SiteProfile) (N : ℕ)
 17286      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A ∈ levelOperatorAlgebra P N) (c : ℂ) :
 17287      NormedSpace.exp (c • A) ∈ levelOperatorAlgebra P N :=
 17288    finite_level_exp_mem P N _ ((levelOperatorAlgebra P N).smul_mem hA c)
 17289  
 17290  theorem finite_level_cocycle_mem (P : SiteProfile) (N : ℕ)
 17291      (H V : TowerHilbert P →L[ℂ] TowerHilbert P)
 17292      (hH : H ∈ levelOperatorAlgebra P N) (hV : V ∈ levelOperatorAlgebra P N) (t : ℝ) :
 17293      NormedSpace.exp (((t : ℂ)*Complex.I) • (H+V)) *
 17294          NormedSpace.exp (((-t : ℂ)*Complex.I) • H) ∈ levelOperatorAlgebra P N :=
 17295    (levelOperatorAlgebra P N).mul_mem
 17296      (finite_level_exp_smul_mem P N _ ((levelOperatorAlgebra P N).add_mem hH hV) _)
 17297      (finite_level_exp_smul_mem P N _ hH _)
 17298  
 17299  theorem finite_level_mono (P : SiteProfile) {N M : ℕ} (h : N ≤ M) :
 17300      levelOperatorAlgebra P N ≤ levelOperatorAlgebra P M := by
 17301    rintro A ⟨a,rfl⟩
 17302    exact ⟨tPush h a,towerPi_compat h a⟩
 17303  
 17304  #print axioms finiteLevelNormedAlgebraRat
 17305  #print axioms finite_level_norm_closed
 17306  #print axioms finite_level_exp_mem
 17307  #print axioms finite_level_exp_smul_mem
 17308  #print axioms finite_level_cocycle_mem
 17309  #print axioms finite_level_mono
 17310  end
 17311  end ChatgptAudit.FiniteLevel
 17312  ''',
 17313      "TGLExt/DerivativeFromLinearCutoffError.lean":
 17314  r'''-- ---------------------------------------------------------------------
 17315  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 17316  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 17317  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 17318  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 17319  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 17320  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 17321  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 17322  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 17323  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 17324  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 17325  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 17326  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 17327  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 17328  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 17329  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 17330  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 17331  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 17332  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 17333  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 17334  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 17335  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 17336  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 17337  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 17338  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 17339  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 17340  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 17341  -- ---------------------------------------------------------------------
 17342  import Mathlib.Analysis.Calculus.Deriv.Slope
 17343  import Mathlib.Topology.MetricSpace.Pseudo.Basic
 17344  import Mathlib.Tactic
 17345  
 17346  set_option autoImplicit false
 17347  set_option maxHeartbeats 600000
 17348  namespace ChatgptAudit.CutoffDerivative
 17349  open Filter Topology
 17350  noncomputable section
 17351  variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
 17352  
 17353  theorem slope_norm_error_le (f g : ℝ → E) (e : ℝ) (he : 0 ≤ e)
 17354      (hzero : g 0 = f 0) (hbound : ∀ t : ℝ, ‖f t-g t‖ ≤ |t| * e) (t : ℝ) :
 17355      ‖slope f 0 t-slope g 0 t‖ ≤ e := by
 17356    by_cases ht : t = 0
 17357    · subst t
 17358      simpa only [slope_def_module,sub_zero,inv_zero,zero_smul,sub_self,norm_zero] using he
 17359    have hdiff : (f t-f 0)-(g t-g 0)=f t-g t := by
 17360      rw [hzero]
 17361      abel
 17362    simp only [slope_def_module,sub_zero,←smul_sub,hdiff,norm_smul,norm_inv,Real.norm_eq_abs]
 17363    calc
 17364      |t|⁻¹ * ‖f t-g t‖ ≤ |t|⁻¹ * (|t| * e) :=
 17365        mul_le_mul_of_nonneg_left (hbound t) (inv_nonneg.mpr (abs_nonneg t))
 17366      _ = e := by rw [←mul_assoc,inv_mul_cancel₀ (abs_ne_zero.mpr ht),one_mul]
 17367  
 17368  theorem hasDerivAt_of_linear_cutoff_error
 17369      (f : ℝ → E) (fN : ℕ → ℝ → E) (dN : ℕ → E) (d : E) (e : ℕ → ℝ)
 17370      (hzero : ∀ N, fN N 0=f 0)
 17371      (hderiv : ∀ N, HasDerivAt (fN N) (dN N) 0)
 17372      (hd : Tendsto dN atTop (𝓝 d))
 17373      (he : ∀ N, 0≤e N) (he0 : Tendsto e atTop (𝓝 0))
 17374      (hbound : ∀ N t, ‖f t-fN N t‖≤ |t| * e N) :
 17375      HasDerivAt f d 0 := by
 17376    apply hasDerivAt_iff_tendsto_slope.mpr
 17377    apply Metric.tendsto_nhds.mpr
 17378    intro ε hε
 17379    have hthird : 0<ε/3 := by positivity
 17380    have hev := he0.eventually (gt_mem_nhds hthird)
 17381    have hdv := Metric.tendsto_nhds.mp hd (ε/3) hthird
 17382    obtain ⟨N,heN,hdN⟩ := (hev.and hdv).exists
 17383    have hsv := Metric.tendsto_nhds.mp (hderiv N).tendsto_slope (ε/3) hthird
 17384    filter_upwards [hsv] with t ht
 17385    have herr : dist (slope f 0 t) (slope (fN N) 0 t)≤e N := by
 17386      rw [dist_eq_norm]
 17387      exact slope_norm_error_le f (fN N) (e N) (he N) (hzero N) (hbound N) t
 17388    have h1 := dist_triangle (slope f 0 t) (slope (fN N) 0 t) d
 17389    have h2 := dist_triangle (slope (fN N) 0 t) (dN N) d
 17390    linarith
 17391  
 17392  omit [NormedSpace ℝ E] in
 17393  theorem cutoff_base_value_eq (f : ℝ → E) (fN : ℕ → ℝ → E) (e : ℕ → ℝ)
 17394      (hbound : ∀ N t, ‖f t-fN N t‖≤ |t| * e N) (N : ℕ) :
 17395      fN N 0=f 0 := by
 17396    have hb := hbound N 0
 17397    simp only [abs_zero,zero_mul] at hb
 17398    exact (sub_eq_zero.mp (norm_eq_zero.mp (le_antisymm hb (norm_nonneg _)))).symm
 17399  
 17400  theorem hasDerivAt_of_linear_cutoff_error_auto_base
 17401      (f : ℝ → E) (fN : ℕ → ℝ → E) (dN : ℕ → E) (d : E) (e : ℕ → ℝ)
 17402      (hderiv : ∀ N, HasDerivAt (fN N) (dN N) 0)
 17403      (hd : Tendsto dN atTop (𝓝 d))
 17404      (he : ∀ N, 0≤e N) (he0 : Tendsto e atTop (𝓝 0))
 17405      (hbound : ∀ N t, ‖f t-fN N t‖≤ |t| * e N) :
 17406      HasDerivAt f d 0 :=
 17407    hasDerivAt_of_linear_cutoff_error f fN dN d e
 17408      (cutoff_base_value_eq f fN e hbound) hderiv hd he he0 hbound
 17409  
 17410  #print axioms slope_norm_error_le
 17411  #print axioms hasDerivAt_of_linear_cutoff_error
 17412  #print axioms cutoff_base_value_eq
 17413  #print axioms hasDerivAt_of_linear_cutoff_error_auto_base
 17414  end
 17415  end ChatgptAudit.CutoffDerivative
 17416  ''',
 17417      "TGLExt/CanonicalCocycleDerivative.lean":
 17418  r'''-- ---------------------------------------------------------------------
 17419  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 17420  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 17421  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 17422  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 17423  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 17424  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 17425  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 17426  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 17427  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 17428  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 17429  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 17430  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 17431  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 17432  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 17433  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 17434  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 17435  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 17436  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 17437  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 17438  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 17439  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 17440  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 17441  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 17442  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 17443  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 17444  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 17445  -- ---------------------------------------------------------------------
 17446  import TGLExt.SummableLikelihoodGenerator
 17447  import Mathlib.Analysis.Calculus.Deriv.Shift
 17448  import Mathlib.Analysis.Calculus.Deriv.Mul
 17449  
 17450  set_option autoImplicit false
 17451  set_option maxHeartbeats 600000
 17452  namespace ChatgptAudit.CocycleDerivative
 17453  open TGLExt ChatgptAudit ChatgptAudit.Cocycle030
 17454  noncomputable section
 17455  
 17456  def canonicalConjugationRealLinear (P : SiteProfile) (t : ℝ) :
 17457      (TowerHilbert P →L[ℂ] TowerHilbert P) →L[ℝ]
 17458        (TowerHilbert P →L[ℂ] TowerHilbert P) where
 17459    toLinearMap := (modularConjugation P t).toAlgEquiv.toLinearMap.restrictScalars ℝ
 17460    cont := modular_conjugation_continuous P t
 17461  
 17462  theorem canonical_conjugation_derivative (P : SiteProfile) (t : ℝ)
 17463      (u : ℝ → (TowerHilbert P →L[ℂ] TowerHilbert P))
 17464      (d : TowerHilbert P →L[ℂ] TowerHilbert P) (h0 : HasDerivAt u d 0) :
 17465      HasDerivAt (fun r => modularConjugation P t (u r))
 17466        (modularConjugation P t d) 0 := by
 17467    convert! (canonicalConjugationRealLinear P t).hasFDerivAt.comp_hasDerivAt 0 h0 using 1
 17468  
 17469  theorem canonical_cocycle_hasDerivAt (P : SiteProfile)
 17470      (u : ℝ → (TowerHilbert P →L[ℂ] TowerHilbert P))
 17471      (d : TowerHilbert P →L[ℂ] TowerHilbert P)
 17472      (hc : ∀ s t : ℝ, u (s+t)=u s*modularConjugation P s (u t))
 17473      (h0 : HasDerivAt u d 0) (t : ℝ) :
 17474      HasDerivAt u (u t*modularConjugation P t d) t := by
 17475    have hm := canonical_conjugation_derivative P t u d h0
 17476    have hp : HasDerivAt (fun r : ℝ => u t*modularConjugation P t (u r))
 17477        (u t*modularConjugation P t d) 0 := by
 17478      convert! (HasDerivAt.const_mul (𝕜 := ℝ)
 17479        (d := fun r : ℝ => modularConjugation P t (u r))
 17480        (d' := modularConjugation P t d) (x := (0 : ℝ)) (u t)
 17481        (by convert! hm using 1)) using 1
 17482    have he : (fun r => u (t+r))=(fun r => u t*modularConjugation P t (u r)) := by
 17483      funext r
 17484      exact hc t r
 17485    rw [←he] at hp
 17486    have hp0 : HasDerivAt (fun r => u (t+r))
 17487        (u t*modularConjugation P t d) (t-t) := by
 17488      simpa only [sub_self] using hp
 17489    have ht := HasDerivAt.comp_sub_const t t hp0
 17490    have hfun : (fun r => u (t+(r-t)))=u := by
 17491      funext r
 17492      congr 1
 17493      ring
 17494    rw [hfun] at ht
 17495    exact ht
 17496  
 17497  theorem canonical_cocycle_generator_equation (P : SiteProfile)
 17498      (u : ℝ → (TowerHilbert P →L[ℂ] TowerHilbert P))
 17499      (V : TowerHilbert P →L[ℂ] TowerHilbert P)
 17500      (hc : ∀ s t : ℝ, u (s+t)=u s*modularConjugation P s (u t))
 17501      (h0 : HasDerivAt u (Complex.I • V) 0) (t : ℝ) :
 17502      HasDerivAt u (u t*(Complex.I • modularConjugation P t V)) t := by
 17503    simpa only [map_smul] using canonical_cocycle_hasDerivAt P u (Complex.I • V) hc h0 t
 17504  
 17505  theorem canonical_cocycle_differentiable (P : SiteProfile)
 17506      (u : ℝ → (TowerHilbert P →L[ℂ] TowerHilbert P))
 17507      (d : TowerHilbert P →L[ℂ] TowerHilbert P)
 17508      (hc : ∀ s t : ℝ, u (s+t)=u s*modularConjugation P s (u t))
 17509      (h0 : HasDerivAt u d 0) :
 17510      Differentiable ℝ u :=
 17511    fun t => (canonical_cocycle_hasDerivAt P u d hc h0 t).differentiableAt
 17512  
 17513  #print axioms canonicalConjugationRealLinear
 17514  #print axioms canonical_conjugation_derivative
 17515  #print axioms canonical_cocycle_hasDerivAt
 17516  #print axioms canonical_cocycle_generator_equation
 17517  #print axioms canonical_cocycle_differentiable
 17518  end
 17519  end ChatgptAudit.CocycleDerivative
 17520  ''',
 17521      "TGLExt/SelectionOutcomeRecord.lean":
 17522  r'''-- ---------------------------------------------------------------------
 17523  -- PEDRA DA BANCADA CHATGPT — LOTE 058..062 (09/09/2026), transposta em 10/09/2026 (ENTREGA_062 = elo do lote)
 17524  -- Os 77 modulos da sessao de 09/09 da bancada (cadeia de copias integradas 63 -> 72 -> 77 sobre a base v337 lida),
 17525  --   1065 teoremas declarados pela bancada. Cinco entregas espontaneas:
 17526  --   058: ATLAS GRAVITACIONAL SELECIONADO — continuidade + amostras densas + cortes racionais determinam o registro em U;
 17527  --     a leitura geometricLogReading caracteriza a sequencia booleana; a selecao por classe instancia IALDState e os
 17528  --     teoremas do Nome; o decodificador devolve classe, g, T e os pesos; Einstein do registro decodificado decorre das
 17529  --     leis de area e conservacao do registro original (jets, Levi-Civita, Ricci, Einstein preservados).
 17530  --   059: caracter completo reconstroi g/T/Einstein condicionado a area e conservacao; COLAGEM da Lambda unico nas
 17531  --     cartas compativeis; naturalidade infinitesimal de Ricci/escalar/Einstein em carta curva; potencial XX somavel
 17532  --     auto-adjunto com cauda em norma; exemplo de acoplamento atestado.
 17533  --   060: COCICLO UNITARIO INFINITO do potencial XX somavel na acao modular canonica; controle uniforme dos cortes;
 17534  --     gerador iV e ODE; grupo beta_t = Ad_u(t) o alpha_t que preserva o fator; transformacao finita de
 17535  --     Levi-Civita/Ricci/escalar/Einstein e lei de transformacao de Einstein nas sobreposicoes metricas abertas.
 17536  --   061: interacao local somavel com termos NAO comutativos (testemunha explicita); unicidade potencial <-> cociclo;
 17537  --     fase central Z^{-it} (gerador i(V - logZ I)); colagem suave selecionada -> Lambda global unico; estado perturbado
 17538  --     de Araki [DERIVED + KNOWN, analitico — NAO Lean].
 17539  --   062: seletor canonico e Born; reconstrucao do registro pelo seletor; entrelacamento angular; caracter da fase
 17540  --     relativa (duas probabilidades de interferencia recuperam a fase); estimativas de localidade de vinculo.
 17541  --   Estatuto: [REAL] o compilado; [DERIVED + KNOWN] Araki; [INPUT] R (o registro) e a origem fisica; [OPEN]
 17542  --   correspondencia fisica seletor-registro, materia/conservacao/area para os mesmos dados, atlas fisico compativel,
 17543  --   alem da classe globalmente limitada, anomalias e UV. Nenhum nome ligado a H3, area fisica ou gate.
 17544  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (INTEGRATION_RESULT 77 -> 72
 17545  --   -> 63); 77/77 hashes lidos dos bytes contra os recibos; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
 17546  --   77/77 contra o kernel v337, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
 17547  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
 17548  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 17549  -- ---------------------------------------------------------------------
 17550  import TGLExt.SelectionAngleReconstruction
 17551  import TGLExt.TheSelectionIsTheBallast
 17552  
 17553  set_option autoImplicit false
 17554  set_option maxHeartbeats 600000
 17555  
 17556  namespace ChatgptAudit.SelectionRecord
 17557  open Matrix Complex TGLExt ChatgptAudit.SelectionAngle ChatgptAudit.Collapse057
 17558  noncomputable section
 17559  
 17560  /-- An angular form, without a preferred representative of its periodic angle. -/
 17561  abbrev AngularForm := {A : QubitMatrix // ∃ θ : ℝ, A = angFamily θ}
 17562  
 17563  /-- A modeled occurrence carries the admissible form and a supplied outcome label. -/
 17564  abbrev AngularOccurrence := AngularForm × Fin 2
 17565  
 17566  /-- The record keeps the phase and the outcome, not merely their common weight. -/
 17567  structure WeightedPhaseRecord where
 17568    weight : ℝ
 17569    phase : ℂ
 17570    outcome : Fin 2
 17571  
 17572  def reflectionWeight (A : QubitMatrix) : ℝ :=
 17573    Complex.normSq (A.mulVec e1 1)
 17574  
 17575  def readRecord (A : QubitMatrix) (outcome : Fin 2) : WeightedPhaseRecord :=
 17576    ⟨reflectionWeight A, phaseReading A, outcome⟩
 17577  
 17578  def encodeOccurrence (x : AngularOccurrence) : WeightedPhaseRecord :=
 17579    readRecord x.1.val x.2
 17580  
 17581  /-- A candidate decoder; its exactness is asserted only on the admissible image. -/
 17582  def decodeRecord (r : WeightedPhaseRecord) : QubitMatrix × Fin 2 :=
 17583    (angularDecoder r.phase, r.outcome)
 17584  
 17585  def recordReadout (r : WeightedPhaseRecord) : QubitMatrix :=
 17586    selectedReadout r.outcome
 17587  
 17588  theorem encode_records_weight (x : AngularOccurrence) :
 17589      (encodeOccurrence x).weight = reflectionWeight x.1.val := rfl
 17590  
 17591  theorem encode_records_phase (x : AngularOccurrence) :
 17592      (encodeOccurrence x).phase = phaseReading x.1.val := rfl
 17593  
 17594  theorem encode_records_outcome (x : AngularOccurrence) :
 17595      (encodeOccurrence x).outcome = x.2 := rfl
 17596  
 17597  theorem decode_encode_occurrence (x : AngularOccurrence) :
 17598      decodeRecord (encodeOccurrence x) = (x.1.val, x.2) := by
 17599    rcases x.1.property with ⟨θ, hθ⟩
 17600    change (angularDecoder (phaseReading x.1.val), x.2) = (x.1.val, x.2)
 17601    rw [hθ, angular_family_reconstructed_from_one_selected_face]
 17602  
 17603  theorem decode_encode_form (x : AngularOccurrence) :
 17604      (decodeRecord (encodeOccurrence x)).1 = x.1.val :=
 17605    congrArg Prod.fst (decode_encode_occurrence x)
 17606  
 17607  theorem decode_encode_outcome (x : AngularOccurrence) :
 17608      (decodeRecord (encodeOccurrence x)).2 = x.2 := rfl
 17609  
 17610  theorem encode_occurrence_injective : Function.Injective encodeOccurrence := by
 17611    intro x y h
 17612    have hd := congrArg decodeRecord h
 17613    rw [decode_encode_occurrence, decode_encode_occurrence] at hd
 17614    apply Prod.ext
 17615    · exact Subtype.ext (congrArg Prod.fst hd)
 17616    · exact congrArg (fun z : QubitMatrix × Fin 2 => z.2) hd
 17617  
 17618  theorem decoded_form_is_admissible (r : WeightedPhaseRecord)
 17619      (h : ∃ x : AngularOccurrence, encodeOccurrence x = r) :
 17620      ∃ θ : ℝ, (decodeRecord r).1 = angFamily θ := by
 17621    rcases h with ⟨x, rfl⟩
 17622    rw [decode_encode_form]
 17623    exact x.1.property
 17624  
 17625  theorem record_round_trip_on_admissible_image (r : WeightedPhaseRecord)
 17626      (h : ∃ x : AngularOccurrence, encodeOccurrence x = r) :
 17627      readRecord (decodeRecord r).1 (decodeRecord r).2 = r := by
 17628    rcases h with ⟨x, rfl⟩
 17629    rw [decode_encode_occurrence]
 17630    rfl
 17631  
 17632  def selectionRecord (p : ℝ) (outcome : Fin 2) : WeightedPhaseRecord :=
 17633    ⟨p, phaseReading (Smat (selectionAngle p)), outcome⟩
 17634  
 17635  theorem selection_record_has_correct_weight {p : ℝ}
 17636      (h0 : 0 ≤ p) (h1 : p ≤ 1) (outcome : Fin 2) :
 17637      readRecord (Smat (selectionAngle p)) outcome = selectionRecord p outcome := by
 17638    have hw : reflectionWeight (Smat (selectionAngle p)) = p :=
 17639      (the_selection_opens_the_boundary h0 h1).1
 17640    simp only [readRecord, selectionRecord, hw]
 17641  
 17642  theorem selection_record_reconstructs_boundary (p : ℝ) (outcome : Fin 2) :
 17643      decodeRecord (selectionRecord p outcome) = (Smat (selectionAngle p), outcome) := by
 17644    change (angularDecoder (phaseReading (Smat (selectionAngle p))), outcome) = _
 17645    rw [← angular_form_is_the_boundary_s_matrix]
 17646    rw [angular_family_reconstructed_from_one_selected_face]
 17647  
 17648  theorem selection_record_is_admissible {p : ℝ}
 17649      (h0 : 0 ≤ p) (h1 : p ≤ 1) (outcome : Fin 2) :
 17650      ∃ x : AngularOccurrence, encodeOccurrence x = selectionRecord p outcome := by
 17651    refine ⟨(⟨Smat (selectionAngle p),
 17652      ⟨selectionAngle p, (angular_form_is_the_boundary_s_matrix _).symm⟩⟩, outcome), ?_⟩
 17653    exact selection_record_has_correct_weight h0 h1 outcome
 17654  
 17655  def fairRecord (outcome : Fin 2) : WeightedPhaseRecord :=
 17656    selectionRecord (1 / 2) outcome
 17657  
 17658  theorem fair_records_share_weight_and_phase :
 17659      (fairRecord 0).weight = (fairRecord 1).weight ∧
 17660      (fairRecord 0).phase = (fairRecord 1).phase := ⟨rfl, rfl⟩
 17661  
 17662  theorem fair_records_share_angle :
 17663      selectionAngle (fairRecord 0).weight = Real.pi / 4 ∧
 17664      selectionAngle (fairRecord 1).weight = Real.pi / 4 :=
 17665    ⟨fair_selection_opens_forty_five, fair_selection_opens_forty_five⟩
 17666  
 17667  theorem fair_records_are_distinct : fairRecord 0 ≠ fairRecord 1 := by
 17668    intro h
 17669    have he := congrArg WeightedPhaseRecord.outcome h
 17670    change (0 : Fin 2) = 1 at he
 17671    exact zero_ne_one he
 17672  
 17673  theorem fair_record_readouts_are_distinct :
 17674      recordReadout (fairRecord 0) ≠ recordReadout (fairRecord 1) := by
 17675    simpa [recordReadout, fairRecord, selectionRecord, selectedReadout] using
 17676      distinct_readout_fixed_points.2.2
 17677  
 17678  theorem fair_record_has_canonical_branch_weight (outcome : Fin 2) :
 17679      branchWeight plusDensity outcome = ((fairRecord outcome).weight : ℂ) := by
 17680    change branchWeight plusDensity outcome = (((1 / 2 : ℝ)) : ℂ)
 17681    rw [(fair_branch_weights outcome).1]
 17682    norm_num
 17683  
 17684  theorem fair_record_reconstructs_canonical_unnormalized_branch (outcome : Fin 2) :
 17685      ((fairRecord outcome).weight : ℂ) • recordReadout (fairRecord outcome) =
 17686        unnormalizedBranch plusDensity outcome := by
 17687    rw [selective_branch_formula, fair_record_has_canonical_branch_weight]
 17688    rfl
 17689  
 17690  theorem fair_record_reconstructs_normalized_readout (outcome : Fin 2) :
 17691      (branchWeight plusDensity outcome)⁻¹ • unnormalizedBranch plusDensity outcome =
 17692        recordReadout (fairRecord outcome) := by
 17693    apply normalized_branch_requires_nonzero_weight
 17694    rw [(fair_branch_weights outcome).1]
 17695    norm_num
 17696  
 17697  theorem forgetting_fair_record_outcome_loses_distinction :
 17698      (fairRecord 0).weight = (fairRecord 1).weight ∧
 17699      (fairRecord 0).phase = (fairRecord 1).phase ∧
 17700      fairRecord 0 ≠ fairRecord 1 :=
 17701    ⟨rfl, rfl, fair_records_are_distinct⟩
 17702  
 17703  /-- Exact record decoding is compatible with irreversibility of the reduction. -/
 17704  theorem angular_record_exactness_does_not_invert_reduction :
 17705      Function.Injective encodeOccurrence ∧
 17706      ¬ ∃ R : QubitMatrix → QubitMatrix, Function.LeftInverse R qubitReduction :=
````
