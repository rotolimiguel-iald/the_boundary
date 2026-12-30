<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 46 de 542 · reading edition, part 46 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 57.344 a 58.653 do um.py; bytes [3280118, 3350884) da fonte (o original exato desta faixa: `curl -L -r 3280118-3350883 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0045.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0047.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0046.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 57344      ((towerPi P a).continuous.comp (profile_gns_map_continuous P Q hpos))) ?_
 57345    intro b
 57346    rw [towerPi_coe,profile_gns_map_coe,profile_gns_pre_left,profile_gns_map_coe]
 57347  
 57348  theorem profile_gns_map_omega (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57349      profileGNSMap P Q hpos (hOmega Q)=globalProfileVector P Q hpos := by
 57350    change profileGNSMap P Q hpos ((tof Q 0 1 : TowerPre Q) : TowerHilbert Q)=_
 57351    rw [profile_gns_map_coe,profile_gns_pre_tof,towerPi_one]
 57352    rfl
 57353  
 57354  theorem profile_gns_range_closed (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57355      IsClosed (range (profileGNSMap P Q hpos)) :=
 57356    (profileGNSIsometry P Q hpos).isometry.isClosedEmbedding.isClosed_range
 57357  
 57358  theorem profile_gns_range_local_invariant (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57359      (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) {y : TowerHilbert P}
 57360      (hy : y∈range (profileGNSMap P Q hpos)) :
 57361      towerPi P a y∈range (profileGNSMap P Q hpos) := by
 57362    obtain ⟨x,rfl⟩ := hy
 57363    exact ⟨towerPi Q a x,profile_gns_map_intertwines P Q hpos N a x⟩
 57364  
 57365  theorem profile_gns_range_omega (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57366      hOmega P∈range (profileGNSMap P Q hpos) := by
 57367    apply (profile_gns_range_closed P Q hpos).mem_of_tendsto (global_profile_inverse_tendsto P Q hpos)
 57368    filter_upwards [] with N
 57369    refine ⟨((tof Q N (relativeFilter (towerW Q N) (towerW P N)) : TowerPre Q) : TowerHilbert Q),?_⟩
 57370    rw [profile_gns_map_coe,profile_gns_pre_tof]
 57371  
 57372  theorem profile_gns_surjective (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57373      Function.Surjective (profileGNSMap P Q hpos) := by
 57374    have hl : range (fun p : TowerPt => towerPi P p.2 (hOmega P)) ⊆ range (profileGNSMap P Q hpos) := by
 57375      rintro _ ⟨p,rfl⟩
 57376      exact profile_gns_range_local_invariant P Q hpos p.1 p.2 (profile_gns_range_omega P Q hpos)
 57377    have hc := closure_minimal hl (profile_gns_range_closed P Q hpos)
 57378    rw [(towerPi_orbit_dense (P := P)).closure_range] at hc
 57379    intro x
 57380    exact hc (mem_univ x)
 57381  
 57382  def profileGNSUnitary (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57383      TowerHilbert Q ≃ₗᵢ[ℂ] TowerHilbert P :=
 57384    LinearIsometryEquiv.ofSurjective (profileGNSIsometry P Q hpos) (profile_gns_surjective P Q hpos)
 57385  
 57386  theorem profile_gns_unitary_apply (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57387      (x : TowerHilbert Q) : profileGNSUnitary P Q hpos x=profileGNSMap P Q hpos x := rfl
 57388  
 57389  theorem profile_gns_unitary_omega (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57390      profileGNSUnitary P Q hpos (hOmega Q)=globalProfileVector P Q hpos :=
 57391    profile_gns_map_omega P Q hpos
 57392  
 57393  theorem profile_gns_unitary_local (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57394      (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 57395      profileGNSUnitary P Q hpos ((tof Q N a : TowerPre Q) : TowerHilbert Q)=
 57396        towerPi P a (globalProfileVector P Q hpos) := by
 57397    rw [profile_gns_unitary_apply,profile_gns_map_coe,profile_gns_pre_tof]
 57398  
 57399  theorem profile_gns_unitary_intertwines (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57400      (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) (x : TowerHilbert Q) :
 57401      profileGNSUnitary P Q hpos (towerPi Q a x)=
 57402        towerPi P a (profileGNSUnitary P Q hpos x) :=
 57403    profile_gns_map_intertwines P Q hpos N a x
 57404  
 57405  #print axioms profile_gns_map_coe
 57406  #print axioms profile_gns_map_continuous
 57407  #print axioms profile_gns_map_add
 57408  #print axioms profile_gns_map_smul
 57409  #print axioms profile_gns_map_norm
 57410  #print axioms profileGNSIsometry
 57411  #print axioms profile_gns_map_intertwines
 57412  #print axioms profile_gns_map_omega
 57413  #print axioms profile_gns_range_closed
 57414  #print axioms profile_gns_range_local_invariant
 57415  #print axioms profile_gns_range_omega
 57416  #print axioms profile_gns_surjective
 57417  #print axioms profileGNSUnitary
 57418  #print axioms profile_gns_unitary_apply
 57419  #print axioms profile_gns_unitary_omega
 57420  #print axioms profile_gns_unitary_local
 57421  #print axioms profile_gns_unitary_intertwines
 57422  end
 57423  end ChatgptAudit.Transport027
 57424  ''',
 57425      "TGLExt/ProfileModularTransport.lean":
 57426  r'''-- ---------------------------------------------------------------------
 57427  -- PEDRA DA BANCADA CHATGPT — ENTREGA_027 (06/09/2026), transposta em 06/09/2026
 57428  -- Lote 027..028: EQUIVALENCIA UNITARIA entre os GNS de perfis com afinidade positiva e o TRANSPORTE
 57429  --   MODULAR com dominios — Tomita do estado global Phi no Hilbert original (grafo fechado, S, J, Delta,
 57430  --   JS = Delta^{1/2} positivo auto-adjunto), grupo modular fortemente continuo que preserva fator e
 57431  --   estado, instancia nao trivial (perfil gradual: autovalor transportado 5/7); RESPOSTA GLOBAL finita
 57432  --   sem corte (familia de amplitude somavel, fiel), limite conjunto corte/tempo, contraexemplo
 57433  --   HARMONICO (entropia relativa finita com incremento modular e entropia DIVERGENTES);
 57434  --   einstein_from_summable_area_matching (condicional). Estatuto [REAL / INPUT / OPEN]: a lei de area
 57435  --   microscopica NAO foi derivada da torre (controle plano o impede); selecao fisica, H3 dinamico,
 57436  --   assinatura e globalizacao seguem INPUT/OPEN.
 57437  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 20/20 + 20/20; manifestos 231/238;
 57438  --   2/2 auditores da bancada exit 0; recompilacao INDEPENDENTE 16/16, axiomas no trio; guarda de
 57439  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 57440  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 57441  -- ---------------------------------------------------------------------
 57442  import TGLExt.ProfileTomitaTransport
 57443  
 57444  set_option autoImplicit false
 57445  set_option maxHeartbeats 16000000
 57446  namespace ChatgptAudit.Transport027
 57447  open Matrix Filter Topology Set TGLExt ChatgptAudit.Profile026
 57448  noncomputable section
 57449  
 57450  def profileJ (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57451      TowerHilbert P ≃ₛₗᵢ[starRingEnd ℂ] TowerHilbert P :=
 57452    (profileGNSUnitary P Q hpos).symm.trans ((towerJequiv Q).trans (profileGNSUnitary P Q hpos))
 57453  
 57454  theorem profile_j_apply (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) (x : TowerHilbert P) :
 57455      profileJ P Q hpos x=profileGNSUnitary P Q hpos
 57456        (towerJ Q ((profileGNSUnitary P Q hpos).symm x)) := rfl
 57457  
 57458  theorem profile_j_involutive (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57459      (x : TowerHilbert P) : profileJ P Q hpos (profileJ P Q hpos x)=x := by
 57460    rw [profile_j_apply,profile_j_apply,LinearIsometryEquiv.symm_apply_apply,
 57461      towerJ_involutive,LinearIsometryEquiv.apply_symm_apply]
 57462  
 57463  theorem profile_j_fixes_vector (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57464      profileJ P Q hpos (globalProfileVector P Q hpos)=globalProfileVector P Q hpos := by
 57465    rw [profile_j_apply,←profile_gns_unitary_omega,LinearIsometryEquiv.symm_apply_apply,
 57466      towerJ_fixes_hOmega]
 57467  
 57468  def profileHalfOperator (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57469      TowerHilbert P →ₗ.[ℂ] TowerHilbert P :=
 57470    unitaryPartial (profileGNSUnitary P Q hpos) (closedModulatorCandidate Q)
 57471  
 57472  def profileDeltaOperator (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57473      TowerHilbert P →ₗ.[ℂ] TowerHilbert P :=
 57474    unitaryPartial (profileGNSUnitary P Q hpos) (towerDeltaClosed Q)
 57475  
 57476  theorem profile_half_domain (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57477      (profileHalfOperator P Q hpos).domain=profileTomitaDomain P Q hpos := rfl
 57478  
 57479  theorem profile_js_equals_half (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57480      (x : profileTomitaDomain P Q hpos) :
 57481      profileJ P Q hpos (profileTomita P Q hpos x)=profileHalfOperator P Q hpos x := by
 57482    rw [profile_j_apply,profile_tomita_apply,LinearIsometryEquiv.symm_apply_apply]
 57483    rfl
 57484  
 57485  theorem profile_tomita_polar (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57486      (x : profileTomitaDomain P Q hpos) :
 57487      profileTomita P Q hpos x=profileJ P Q hpos (profileHalfOperator P Q hpos x) := by
 57488    rw [←profile_js_equals_half,profile_j_involutive]
 57489  
 57490  theorem profile_half_selfadjoint (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57491      IsSelfAdjoint (profileHalfOperator P Q hpos) :=
 57492    unitary_partial_selfadjoint _ _ (modulatorCandidate_domain_dense (P := Q))
 57493      (modulatorCandidate_selfadjoint (P := Q))
 57494  
 57495  theorem profile_half_positive (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57496      (x : (profileHalfOperator P Q hpos).domain) :
 57497      0≤(inner ℂ (x : TowerHilbert P) (profileHalfOperator P Q hpos x)).re :=
 57498    unitary_partial_positive _ _ (modulatorCandidate_positive (P := Q)) x
 57499  
 57500  theorem profile_half_closed (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57501      (profileHalfOperator P Q hpos).IsClosed :=
 57502    unitary_partial_closed _ _ (modulatorCandidate_is_closed (P := Q))
 57503  
 57504  theorem profile_delta_selfadjoint (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57505      IsSelfAdjoint (profileDeltaOperator P Q hpos) :=
 57506    unitary_partial_selfadjoint _ _ (squareDomain_dense (P := Q)) (delta_selfadjoint (P := Q))
 57507  
 57508  theorem profile_delta_positive (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57509      (x : (profileDeltaOperator P Q hpos).domain) :
 57510      0≤(inner ℂ (x : TowerHilbert P) (profileDeltaOperator P Q hpos x)).re :=
 57511    unitary_partial_positive _ _ (delta_positive (P := Q)) x
 57512  
 57513  theorem profile_delta_closed (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57514      (profileDeltaOperator P Q hpos).IsClosed :=
 57515    unitary_partial_closed _ _ (delta_closed (P := Q))
 57516  
 57517  theorem profile_delta_domain_dense (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57518      Dense ((profileDeltaOperator P Q hpos).domain : Set (TowerHilbert P)) :=
 57519    unitary_partial_domain_dense _ _ (squareDomain_dense (P := Q))
 57520  
 57521  theorem profile_delta_domain_iff (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57522      (x : TowerHilbert P) :
 57523      x∈(profileDeltaOperator P Q hpos).domain ↔
 57524        ∃ hx : x∈(profileHalfOperator P Q hpos).domain,
 57525          profileHalfOperator P Q hpos ⟨x,hx⟩∈(profileHalfOperator P Q hpos).domain := by
 57526    change (profileGNSUnitary P Q hpos).symm x∈modularSquareDomain Q ↔ _
 57527    rw [squareDomain_iff]
 57528    constructor
 57529    · rintro ⟨hx,hax⟩
 57530      refine ⟨hx,?_⟩
 57531      change (profileGNSUnitary P Q hpos).symm (profileGNSUnitary P Q hpos
 57532        (closedModulatorCandidate Q (unitaryPartialInput (profileGNSUnitary P Q hpos)
 57533          (closedModulatorCandidate Q) ⟨x,hx⟩)))∈(closedModulatorCandidate Q).domain
 57534      rw [LinearIsometryEquiv.symm_apply_apply]
 57535      exact hax
 57536    · rintro ⟨hx,hax⟩
 57537      refine ⟨hx,?_⟩
 57538      change (profileGNSUnitary P Q hpos).symm (profileGNSUnitary P Q hpos
 57539        (closedModulatorCandidate Q (unitaryPartialInput (profileGNSUnitary P Q hpos)
 57540          (closedModulatorCandidate Q) ⟨x,hx⟩)))∈(closedModulatorCandidate Q).domain at hax
 57541      rw [LinearIsometryEquiv.symm_apply_apply] at hax
 57542      exact hax
 57543  
 57544  def profileSquareInput (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57545      (x : (profileDeltaOperator P Q hpos).domain) : (profileHalfOperator P Q hpos).domain :=
 57546    ⟨x,((profile_delta_domain_iff P Q hpos (x : TowerHilbert P)).mp x.property).choose⟩
 57547  
 57548  def profileSquareMid (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57549      (x : (profileDeltaOperator P Q hpos).domain) : (profileHalfOperator P Q hpos).domain :=
 57550    ⟨profileHalfOperator P Q hpos (profileSquareInput P Q hpos x),
 57551      ((profile_delta_domain_iff P Q hpos (x : TowerHilbert P)).mp x.property).choose_spec⟩
 57552  
 57553  theorem profile_delta_is_square (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57554      (x : (profileDeltaOperator P Q hpos).domain) :
 57555      profileDeltaOperator P Q hpos x=profileHalfOperator P Q hpos (profileSquareMid P Q hpos x) := by
 57556    let e := profileGNSUnitary P Q hpos
 57557    let z : modularSquareDomain Q := unitaryPartialInput e (towerDeltaClosed Q) x
 57558    have hi : unitaryPartialInput e (closedModulatorCandidate Q) (profileSquareInput P Q hpos x)=
 57559        squareInput Q z := Subtype.ext rfl
 57560    have hm : unitaryPartialInput e (closedModulatorCandidate Q) (profileSquareMid P Q hpos x)=
 57561        squareMid Q z := by
 57562      apply Subtype.ext
 57563      change e.symm (e (closedModulatorCandidate Q
 57564        (unitaryPartialInput e (closedModulatorCandidate Q) (profileSquareInput P Q hpos x))))=
 57565        closedModulatorCandidate Q (squareInput Q z)
 57566      rw [e.symm_apply_apply,hi]
 57567    change e (towerDeltaClosed Q z)=
 57568      e (closedModulatorCandidate Q (unitaryPartialInput e (closedModulatorCandidate Q) (profileSquareMid P Q hpos x)))
 57569    rw [delta_apply,hm]
 57570  
 57571  theorem profile_local_mem_half (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57572      (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 57573      towerPi P a (globalProfileVector P Q hpos)∈(profileHalfOperator P Q hpos).domain := by
 57574    change (profileGNSUnitary P Q hpos).symm (towerPi P a (globalProfileVector P Q hpos))∈closedTomitaDomain Q
 57575    rw [←profile_gns_unitary_local P Q hpos N a,LinearIsometryEquiv.symm_apply_apply]
 57576    exact local_vector_mem_domain a
 57577  
 57578  theorem profile_half_local (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57579      (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 57580      profileHalfOperator P Q hpos
 57581        ⟨towerPi P a (globalProfileVector P Q hpos),profile_local_mem_half P Q hpos N a⟩=
 57582          towerPi P (towerDeltaHalfLevel Q N a) (globalProfileVector P Q hpos) := by
 57583    have hi : unitaryPartialInput (profileGNSUnitary P Q hpos) (closedModulatorCandidate Q)
 57584        ⟨towerPi P a (globalProfileVector P Q hpos),profile_local_mem_half P Q hpos N a⟩=
 57585          (⟨((tof Q N a : TowerPre Q) : TowerHilbert Q),local_vector_mem_domain a⟩ : closedTomitaDomain Q) := by
 57586      apply Subtype.ext
 57587      change (profileGNSUnitary P Q hpos).symm (towerPi P a (globalProfileVector P Q hpos))=_
 57588      rw [←profile_gns_unitary_local P Q hpos N a,LinearIsometryEquiv.symm_apply_apply]
 57589    change profileGNSUnitary P Q hpos (closedModulatorCandidate Q
 57590      (unitaryPartialInput (profileGNSUnitary P Q hpos) (closedModulatorCandidate Q)
 57591        ⟨towerPi P a (globalProfileVector P Q hpos),profile_local_mem_half P Q hpos N a⟩))=_
 57592    rw [hi]
 57593    exact (congrArg (profileGNSUnitary P Q hpos) (modulatorCandidate_local (P := Q) a)).trans
 57594      (profile_gns_unitary_local P Q hpos N (towerDeltaHalfLevel Q N a))
 57595  
 57596  theorem profile_local_mem_delta (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57597      (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 57598      towerPi P a (globalProfileVector P Q hpos)∈(profileDeltaOperator P Q hpos).domain := by
 57599    change (profileGNSUnitary P Q hpos).symm (towerPi P a (globalProfileVector P Q hpos))∈modularSquareDomain Q
 57600    rw [←profile_gns_unitary_local P Q hpos N a,LinearIsometryEquiv.symm_apply_apply]
 57601    exact levelSpace_mem_squareDomain (N := N) ⟨a,rfl⟩
 57602  
 57603  theorem profile_delta_local (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57604      (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 57605      profileDeltaOperator P Q hpos
 57606        ⟨towerPi P a (globalProfileVector P Q hpos),profile_local_mem_delta P Q hpos N a⟩=
 57607          towerPi P (towerDeltaLevel Q N a) (globalProfileVector P Q hpos) := by
 57608    have hi : unitaryPartialInput (profileGNSUnitary P Q hpos) (towerDeltaClosed Q)
 57609        ⟨towerPi P a (globalProfileVector P Q hpos),profile_local_mem_delta P Q hpos N a⟩=
 57610          (⟨((tof Q N a : TowerPre Q) : TowerHilbert Q),
 57611            levelSpace_mem_squareDomain (N := N) ⟨a,rfl⟩⟩ : modularSquareDomain Q) := by
 57612      apply Subtype.ext
 57613      change (profileGNSUnitary P Q hpos).symm (towerPi P a (globalProfileVector P Q hpos))=_
 57614      rw [←profile_gns_unitary_local P Q hpos N a,LinearIsometryEquiv.symm_apply_apply]
 57615    change profileGNSUnitary P Q hpos (towerDeltaClosed Q
 57616      (unitaryPartialInput (profileGNSUnitary P Q hpos) (towerDeltaClosed Q)
 57617        ⟨towerPi P a (globalProfileVector P Q hpos),profile_local_mem_delta P Q hpos N a⟩))=_
 57618    rw [hi]
 57619    exact (congrArg (profileGNSUnitary P Q hpos) (square_local (P := Q) N a)).trans
 57620      (profile_gns_unitary_local P Q hpos N (towerDeltaLevel Q N a))
 57621  
 57622  #print axioms profileJ
 57623  #print axioms profile_j_apply
 57624  #print axioms profile_j_involutive
 57625  #print axioms profile_j_fixes_vector
 57626  #print axioms profileHalfOperator
 57627  #print axioms profileDeltaOperator
 57628  #print axioms profile_half_domain
 57629  #print axioms profile_js_equals_half
 57630  #print axioms profile_tomita_polar
 57631  #print axioms profile_half_selfadjoint
 57632  #print axioms profile_half_positive
 57633  #print axioms profile_half_closed
 57634  #print axioms profile_delta_selfadjoint
 57635  #print axioms profile_delta_positive
 57636  #print axioms profile_delta_closed
 57637  #print axioms profile_delta_domain_dense
 57638  #print axioms profile_delta_domain_iff
 57639  #print axioms profile_delta_is_square
 57640  #print axioms profile_local_mem_half
 57641  #print axioms profile_half_local
 57642  #print axioms profile_local_mem_delta
 57643  #print axioms profile_delta_local
 57644  end
 57645  end ChatgptAudit.Transport027
 57646  ''',
 57647      "TGLExt/ProfileTomitaTransport.lean":
 57648  r'''-- ---------------------------------------------------------------------
 57649  -- PEDRA DA BANCADA CHATGPT — ENTREGA_027 (06/09/2026), transposta em 06/09/2026
 57650  -- Lote 027..028: EQUIVALENCIA UNITARIA entre os GNS de perfis com afinidade positiva e o TRANSPORTE
 57651  --   MODULAR com dominios — Tomita do estado global Phi no Hilbert original (grafo fechado, S, J, Delta,
 57652  --   JS = Delta^{1/2} positivo auto-adjunto), grupo modular fortemente continuo que preserva fator e
 57653  --   estado, instancia nao trivial (perfil gradual: autovalor transportado 5/7); RESPOSTA GLOBAL finita
 57654  --   sem corte (familia de amplitude somavel, fiel), limite conjunto corte/tempo, contraexemplo
 57655  --   HARMONICO (entropia relativa finita com incremento modular e entropia DIVERGENTES);
 57656  --   einstein_from_summable_area_matching (condicional). Estatuto [REAL / INPUT / OPEN]: a lei de area
 57657  --   microscopica NAO foi derivada da torre (controle plano o impede); selecao fisica, H3 dinamico,
 57658  --   assinatura e globalizacao seguem INPUT/OPEN.
 57659  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 20/20 + 20/20; manifestos 231/238;
 57660  --   2/2 auditores da bancada exit 0; recompilacao INDEPENDENTE 16/16, axiomas no trio; guarda de
 57661  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 57662  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 57663  -- ---------------------------------------------------------------------
 57664  import TGLExt.UnitaryPartialTransport
 57665  
 57666  set_option autoImplicit false
 57667  set_option maxHeartbeats 16000000
 57668  namespace ChatgptAudit.Transport027
 57669  open Matrix Filter Topology Set TGLExt ChatgptAudit.Profile026
 57670  noncomputable section
 57671  
 57672  def profilePairHomeomorph (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57673      (TowerHilbert Q×TowerHilbert Q) ≃ₜ (TowerHilbert P×TowerHilbert P) :=
 57674    (profileGNSUnitary P Q hpos).toHomeomorph.prodCongr (profileGNSUnitary P Q hpos).toHomeomorph
 57675  
 57676  def profileTomitaGraph (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57677      Set (TowerHilbert P×TowerHilbert P) :=
 57678    {p | ∃ A : TowerHilbert P →L[ℂ] TowerHilbert P,
 57679      A∈theFactorObject P ∧
 57680        p=(A (globalProfileVector P Q hpos),(star A) (globalProfileVector P Q hpos))}
 57681  
 57682  theorem profile_tomita_graph_image (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57683      profilePairHomeomorph P Q hpos '' tomitaGraph Q=profileTomitaGraph P Q hpos := by
 57684    ext p
 57685    constructor
 57686    · rintro ⟨q,⟨A,hA,rfl⟩,rfl⟩
 57687      refine ⟨profileFactorConjugation P Q hpos A,(profile_factor_conjugation_iff P Q hpos A).mp hA,?_⟩
 57688      change (profileGNSUnitary P Q hpos (A (hOmega Q)),
 57689        profileGNSUnitary P Q hpos ((star A) (hOmega Q)))=_
 57690      rw [←map_star (profileFactorConjugation P Q hpos) A]
 57691      simp only [profile_factor_conjugation_vector]
 57692    · rintro ⟨A,hA,rfl⟩
 57693      refine ⟨((profileFactorConjugation P Q hpos).symm A (hOmega Q),
 57694        (star ((profileFactorConjugation P Q hpos).symm A)) (hOmega Q)),
 57695        ⟨(profileFactorConjugation P Q hpos).symm A,profile_factor_inverse_mem P Q hpos A hA,rfl⟩,?_⟩
 57696      change (profileGNSUnitary P Q hpos ((profileFactorConjugation P Q hpos).symm A (hOmega Q)),
 57697        profileGNSUnitary P Q hpos ((star ((profileFactorConjugation P Q hpos).symm A)) (hOmega Q)))=_
 57698      rw [←profile_factor_conjugation_vector,←profile_factor_conjugation_vector]
 57699      simp only [map_star,StarAlgEquiv.apply_symm_apply]
 57700  
 57701  theorem profile_tomita_closed_graph_image (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57702      profilePairHomeomorph P Q hpos '' closure (tomitaGraph Q)=closure (profileTomitaGraph P Q hpos) := by
 57703    rw [(profilePairHomeomorph P Q hpos).image_closure,profile_tomita_graph_image]
 57704  
 57705  theorem profile_tomita_closed_graph_iff (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57706      (x y : TowerHilbert P) :
 57707      (x,y)∈closure (profileTomitaGraph P Q hpos) ↔
 57708        ((profileGNSUnitary P Q hpos).symm x,(profileGNSUnitary P Q hpos).symm y)∈closure (tomitaGraph Q) := by
 57709    rw [←profile_tomita_closed_graph_image]
 57710    change (x,y)∈profilePairHomeomorph P Q hpos '' closure (tomitaGraph Q) ↔
 57711      (profilePairHomeomorph P Q hpos).symm (x,y)∈closure (tomitaGraph Q)
 57712    constructor
 57713    · rintro ⟨p,hp,hp'⟩
 57714      rw [←hp',(profilePairHomeomorph P Q hpos).symm_apply_apply]
 57715      exact hp
 57716    · intro hp
 57717      exact ⟨(profilePairHomeomorph P Q hpos).symm (x,y),hp,
 57718        (profilePairHomeomorph P Q hpos).apply_symm_apply (x,y)⟩
 57719  
 57720  def profileTomitaDomain (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57721      Submodule ℂ (TowerHilbert P) :=
 57722    unitaryPartialDomain (profileGNSUnitary P Q hpos) (closedModulatorCandidate Q)
 57723  
 57724  def profileTomita (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57725      profileTomitaDomain P Q hpos →ₛₗ[starRingEnd ℂ] TowerHilbert P :=
 57726    (profileGNSUnitary P Q hpos).toLinearEquiv.toLinearMap.comp
 57727      ((closedTomita Q).comp
 57728        (unitaryPartialInput (profileGNSUnitary P Q hpos) (closedModulatorCandidate Q)))
 57729  
 57730  theorem profile_tomita_apply (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57731      (x : profileTomitaDomain P Q hpos) :
 57732      profileTomita P Q hpos x=profileGNSUnitary P Q hpos
 57733        (closedTomita Q (unitaryPartialInput (profileGNSUnitary P Q hpos) (closedModulatorCandidate Q) x)) := rfl
 57734  
 57735  theorem profile_tomita_graph (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57736      (x : profileTomitaDomain P Q hpos) :
 57737      ((x : TowerHilbert P),profileTomita P Q hpos x)∈closure (profileTomitaGraph P Q hpos) := by
 57738    apply (profile_tomita_closed_graph_iff P Q hpos _ _).mpr
 57739    rw [profile_tomita_apply,LinearIsometryEquiv.symm_apply_apply]
 57740    exact closedTomita_graph (unitaryPartialInput (profileGNSUnitary P Q hpos) (closedModulatorCandidate Q) x)
 57741  
 57742  theorem profile_tomita_domain_iff (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57743      (x : TowerHilbert P) :
 57744      x∈profileTomitaDomain P Q hpos ↔ ∃ y, (x,y)∈closure (profileTomitaGraph P Q hpos) := by
 57745    constructor
 57746    · intro hx
 57747      exact ⟨profileTomita P Q hpos ⟨x,hx⟩,profile_tomita_graph P Q hpos ⟨x,hx⟩⟩
 57748    · rintro ⟨y,hxy⟩
 57749      exact ⟨(profileGNSUnitary P Q hpos).symm y,
 57750        (profile_tomita_closed_graph_iff P Q hpos x y).mp hxy⟩
 57751  
 57752  theorem profile_tomita_graph_single_valued (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57753      (x y z : TowerHilbert P)
 57754      (hy : (x,y)∈closure (profileTomitaGraph P Q hpos))
 57755      (hz : (x,z)∈closure (profileTomitaGraph P Q hpos)) : y=z := by
 57756    apply (profileGNSUnitary P Q hpos).symm.injective
 57757    exact tomita_graph_closure_single_valued _ _ _
 57758      ((profile_tomita_closed_graph_iff P Q hpos x y).mp hy)
 57759      ((profile_tomita_closed_graph_iff P Q hpos x z).mp hz)
 57760  
 57761  theorem profile_tomita_closed_graph_eq (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57762      range (fun x : profileTomitaDomain P Q hpos =>
 57763        ((x : TowerHilbert P),profileTomita P Q hpos x))=closure (profileTomitaGraph P Q hpos) := by
 57764    ext p
 57765    constructor
 57766    · rintro ⟨x,rfl⟩
 57767      exact profile_tomita_graph P Q hpos x
 57768    · intro hp
 57769      let x : profileTomitaDomain P Q hpos :=
 57770        ⟨p.1,(profile_tomita_domain_iff P Q hpos p.1).mpr ⟨p.2,hp⟩⟩
 57771      refine ⟨x,Prod.ext rfl ?_⟩
 57772      exact profile_tomita_graph_single_valued P Q hpos p.1 _ p.2
 57773        (profile_tomita_graph P Q hpos x) hp
 57774  
 57775  theorem profile_tomita_is_closed (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57776      IsClosed (range (fun x : profileTomitaDomain P Q hpos =>
 57777        ((x : TowerHilbert P),profileTomita P Q hpos x))) := by
 57778    rw [profile_tomita_closed_graph_eq]
 57779    exact isClosed_closure
 57780  
 57781  theorem profile_tomita_domain_dense (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q) :
 57782      Dense (profileTomitaDomain P Q hpos : Set (TowerHilbert P)) :=
 57783    unitary_partial_domain_dense (profileGNSUnitary P Q hpos) (closedModulatorCandidate Q)
 57784      (modulatorCandidate_domain_dense (P := Q))
 57785  
 57786  theorem profile_factor_vector_mem_tomita (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57787      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A∈theFactorObject P) :
 57788      A (globalProfileVector P Q hpos)∈profileTomitaDomain P Q hpos := by
 57789    rw [profile_tomita_domain_iff]
 57790    exact ⟨(star A) (globalProfileVector P Q hpos),subset_closure ⟨A,hA,rfl⟩⟩
 57791  
 57792  theorem profile_tomita_extends_star (P Q : SiteProfile) (hpos : 0<profileAffinityLimit P Q)
 57793      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A∈theFactorObject P) :
 57794      profileTomita P Q hpos ⟨A (globalProfileVector P Q hpos),profile_factor_vector_mem_tomita P Q hpos A hA⟩=
 57795        (star A) (globalProfileVector P Q hpos) :=
 57796    profile_tomita_graph_single_valued P Q hpos _ _ _
 57797      (profile_tomita_graph P Q hpos ⟨_,profile_factor_vector_mem_tomita P Q hpos A hA⟩)
 57798      (subset_closure ⟨A,hA,rfl⟩)
 57799  
 57800  #print axioms profile_tomita_graph_image
 57801  #print axioms profile_tomita_closed_graph_image
 57802  #print axioms profile_tomita_closed_graph_iff
 57803  #print axioms profileTomita
 57804  #print axioms profile_tomita_apply
 57805  #print axioms profile_tomita_graph
 57806  #print axioms profile_tomita_domain_iff
 57807  #print axioms profile_tomita_graph_single_valued
 57808  #print axioms profile_tomita_closed_graph_eq
 57809  #print axioms profile_tomita_is_closed
 57810  #print axioms profile_tomita_domain_dense
 57811  #print axioms profile_factor_vector_mem_tomita
 57812  #print axioms profile_tomita_extends_star
 57813  end
 57814  end ChatgptAudit.Transport027
 57815  ''',
 57816      "TGLExt/ProfileTransportControls.lean":
 57817  r'''-- ---------------------------------------------------------------------
 57818  -- PEDRA DA BANCADA CHATGPT — ENTREGA_027 (06/09/2026), transposta em 06/09/2026
 57819  -- Lote 027..028: EQUIVALENCIA UNITARIA entre os GNS de perfis com afinidade positiva e o TRANSPORTE
 57820  --   MODULAR com dominios — Tomita do estado global Phi no Hilbert original (grafo fechado, S, J, Delta,
 57821  --   JS = Delta^{1/2} positivo auto-adjunto), grupo modular fortemente continuo que preserva fator e
 57822  --   estado, instancia nao trivial (perfil gradual: autovalor transportado 5/7); RESPOSTA GLOBAL finita
 57823  --   sem corte (familia de amplitude somavel, fiel), limite conjunto corte/tempo, contraexemplo
 57824  --   HARMONICO (entropia relativa finita com incremento modular e entropia DIVERGENTES);
 57825  --   einstein_from_summable_area_matching (condicional). Estatuto [REAL / INPUT / OPEN]: a lei de area
 57826  --   microscopica NAO foi derivada da torre (controle plano o impede); selecao fisica, H3 dinamico,
 57827  --   assinatura e globalizacao seguem INPUT/OPEN.
 57828  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 20/20 + 20/20; manifestos 231/238;
 57829  --   2/2 auditores da bancada exit 0; recompilacao INDEPENDENTE 16/16, axiomas no trio; guarda de
 57830  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 57831  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 57832  -- ---------------------------------------------------------------------
 57833  import TGLExt.ProfileFlowTransport
 57834  
 57835  set_option autoImplicit false
 57836  set_option maxHeartbeats 16000000
 57837  namespace ChatgptAudit.Transport027
 57838  open Matrix Filter Topology Set UniformSpace TGLExt ChatgptAudit.Profile026 ChatgptAudit.Thermal025
 57839  noncomputable section
 57840  
 57841  theorem relative_filter_same {ι : Type} [DecidableEq ι] (p : ι → ℝ) (hp : ∀ i, 0<p i) :
 57842      relativeFilter p p=1 := by
 57843    ext i j
 57844    by_cases hij : i=j
 57845    · subst j
 57846      simp [relativeFilter,ne_of_gt (hp i)]
 57847    · simp [relativeFilter,hij]
 57848  
 57849  theorem profile_vectors_same (P : SiteProfile) (N : ℕ) :
 57850      profileVector P P N=hOmega P := by
 57851    rw [profileVector,relative_filter_same _ (towerW_pos P N),towerPi_one]
 57852    rfl
 57853  
 57854  theorem global_profile_vector_same (P : SiteProfile) (hpos : 0<profileAffinityLimit P P) :
 57855      globalProfileVector P P hpos=hOmega P := by
 57856    have ht := global_profile_vector_tendsto P P hpos
 57857    change Tendsto (fun N => profileVector P P N) atTop (𝓝 (globalProfileVector P P hpos)) at ht
 57858    simp only [profile_vectors_same] at ht
 57859    exact tendsto_nhds_unique ht tendsto_const_nhds
 57860  
 57861  theorem profile_unitary_self (P : SiteProfile) (hpos : 0<profileAffinityLimit P P)
 57862      (x : TowerHilbert P) : profileGNSUnitary P P hpos x=x := by
 57863    refine Completion.induction_on x
 57864      (isClosed_eq (profileGNSUnitary P P hpos).continuous continuous_id) ?_
 57865    intro a
 57866    obtain ⟨N,b,rfl⟩ := exists_tof a
 57867    rw [profile_gns_unitary_local,global_profile_vector_same,towerPi_omega]
 57868  
 57869  theorem profile_unitary_self_symm (P : SiteProfile) (hpos : 0<profileAffinityLimit P P)
 57870      (x : TowerHilbert P) : (profileGNSUnitary P P hpos).symm x=x := by
 57871    have h := (profileGNSUnitary P P hpos).apply_symm_apply x
 57872    rw [profile_unitary_self] at h
 57873    exact h
 57874  
 57875  theorem profile_factor_conjugation_self (P : SiteProfile) (hpos : 0<profileAffinityLimit P P)
 57876      (A : TowerHilbert P →L[ℂ] TowerHilbert P) : profileFactorConjugation P P hpos A=A := by
 57877    ext x
 57878    rw [profile_factor_conjugation_apply,profile_unitary_self_symm,profile_unitary_self]
 57879  
 57880  theorem profile_j_self (P : SiteProfile) (hpos : 0<profileAffinityLimit P P)
 57881      (x : TowerHilbert P) : profileJ P P hpos x=towerJ P x := by
 57882    rw [profile_j_apply,profile_unitary_self_symm,profile_unitary_self]
 57883  
 57884  theorem profile_flow_self (P : SiteProfile) (hpos : 0<profileAffinityLimit P P)
 57885      (t : ℝ) (x : TowerHilbert P) : profileModularFlow P P hpos t x=modularFlow P t x := by
 57886    rw [profile_flow_apply,profile_unitary_self_symm,profile_unitary_self]
 57887  
 57888  theorem gradual_profile_vector_ne_reference :
 57889      globalProfileVector thirdThermalReference gradualProfile gradual_profile_affinity_positive≠hOmega thirdThermalReference := by
 57890    intro hv
 57891    apply gradual_state_not_reference
 57892    funext A
 57893    change inner ℂ (globalProfileVector thirdThermalReference gradualProfile gradual_profile_affinity_positive)
 57894        (A (globalProfileVector thirdThermalReference gradualProfile gradual_profile_affinity_positive))=
 57895      inner ℂ (hOmega thirdThermalReference) (A (hOmega thirdThermalReference))
 57896    rw [hv]
 57897  
 57898  theorem old_modular_orbit_ne_gradual (t : ℝ) :
 57899      modularFlow thirdThermalReference t (hOmega thirdThermalReference)≠
 57900        globalProfileVector thirdThermalReference gradualProfile gradual_profile_affinity_positive := by
 57901    rw [modularFlow_fixes_omega]
 57902    exact Ne.symm gradual_profile_vector_ne_reference
 57903  
 57904  theorem gradual_first_eigenvalue :
 57905      localEigenvalue gradualProfile 0 (0 : Fin 2) 1=5/7 := by
 57906    norm_num [localEigenvalue,towerW,siteW,gradualProfile]
 57907  
 57908  theorem reference_first_eigenvalue :
 57909      localEigenvalue thirdThermalReference 0 (0 : Fin 2) 1=1/2 := by
 57910    norm_num [localEigenvalue,towerW,siteW,thirdThermalReference]
 57911  
 57912  theorem gradual_eigenvalue_differs :
 57913      localEigenvalue gradualProfile 0 (0 : Fin 2) 1≠
 57914        localEigenvalue thirdThermalReference 0 (0 : Fin 2) 1 := by
 57915    rw [gradual_first_eigenvalue,reference_first_eigenvalue]
 57916    norm_num
 57917  
 57918  theorem gradual_transported_delta_value :
 57919      profileDeltaOperator thirdThermalReference gradualProfile gradual_profile_affinity_positive
 57920        ⟨profileEigenvector thirdThermalReference gradualProfile gradual_profile_affinity_positive 0 0 1,
 57921          profile_eigenvector_mem_delta _ _ _ 0 0 1⟩=
 57922        (5/7 : ℂ) • profileEigenvector thirdThermalReference gradualProfile gradual_profile_affinity_positive 0 0 1 := by
 57923    rw [profile_delta_eigenvector,gradual_first_eigenvalue]
 57924    norm_num
 57925  
 57926  theorem gradual_transported_flow_value (t : ℝ) :
 57927      profileModularFlow thirdThermalReference gradualProfile gradual_profile_affinity_positive t
 57928        (profileEigenvector thirdThermalReference gradualProfile gradual_profile_affinity_positive 0 0 1)=
 57929        modularPhase t (Real.log (5/7)) •
 57930          profileEigenvector thirdThermalReference gradualProfile gradual_profile_affinity_positive 0 0 1 := by
 57931    rw [profile_flow_eigenvector,gradual_first_eigenvalue]
 57932  
 57933  #print axioms relative_filter_same
 57934  #print axioms profile_vectors_same
 57935  #print axioms global_profile_vector_same
 57936  #print axioms profile_unitary_self
 57937  #print axioms profile_unitary_self_symm
 57938  #print axioms profile_factor_conjugation_self
 57939  #print axioms profile_j_self
 57940  #print axioms profile_flow_self
 57941  #print axioms gradual_profile_vector_ne_reference
 57942  #print axioms old_modular_orbit_ne_gradual
 57943  #print axioms gradual_first_eigenvalue
 57944  #print axioms reference_first_eigenvalue
 57945  #print axioms gradual_eigenvalue_differs
 57946  #print axioms gradual_transported_delta_value
 57947  #print axioms gradual_transported_flow_value
 57948  end
 57949  end ChatgptAudit.Transport027
 57950  ''',
 57951      "TGLExt/UnitaryPartialTransport.lean":
 57952  r'''-- ---------------------------------------------------------------------
 57953  -- PEDRA DA BANCADA CHATGPT — ENTREGA_027 (06/09/2026), transposta em 06/09/2026
 57954  -- Lote 027..028: EQUIVALENCIA UNITARIA entre os GNS de perfis com afinidade positiva e o TRANSPORTE
 57955  --   MODULAR com dominios — Tomita do estado global Phi no Hilbert original (grafo fechado, S, J, Delta,
 57956  --   JS = Delta^{1/2} positivo auto-adjunto), grupo modular fortemente continuo que preserva fator e
 57957  --   estado, instancia nao trivial (perfil gradual: autovalor transportado 5/7); RESPOSTA GLOBAL finita
 57958  --   sem corte (familia de amplitude somavel, fiel), limite conjunto corte/tempo, contraexemplo
 57959  --   HARMONICO (entropia relativa finita com incremento modular e entropia DIVERGENTES);
 57960  --   einstein_from_summable_area_matching (condicional). Estatuto [REAL / INPUT / OPEN]: a lei de area
 57961  --   microscopica NAO foi derivada da torre (controle plano o impede); selecao fisica, H3 dinamico,
 57962  --   assinatura e globalizacao seguem INPUT/OPEN.
 57963  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 20/20 + 20/20; manifestos 231/238;
 57964  --   2/2 auditores da bancada exit 0; recompilacao INDEPENDENTE 16/16, axiomas no trio; guarda de
 57965  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 57966  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 57967  -- ---------------------------------------------------------------------
 57968  import TGLExt.ProfileFactorTransport
 57969  import Mathlib.Analysis.InnerProductSpace.LinearPMap
 57970  
 57971  set_option autoImplicit false
 57972  set_option maxHeartbeats 16000000
 57973  namespace ChatgptAudit.Transport027
 57974  open Filter Topology Set
 57975  noncomputable section
 57976  variable {E F : Type} [NormedAddCommGroup E] [InnerProductSpace ℂ E]
 57977    [NormedAddCommGroup F] [InnerProductSpace ℂ F]
 57978  
 57979  def unitaryPartialDomain (e : E ≃ₗᵢ[ℂ] F) (T : E →ₗ.[ℂ] E) : Submodule ℂ F :=
 57980    T.domain.comap e.symm.toLinearEquiv.toLinearMap
 57981  
 57982  def unitaryPartialInput (e : E ≃ₗᵢ[ℂ] F) (T : E →ₗ.[ℂ] E) :
 57983      unitaryPartialDomain e T →ₗ[ℂ] T.domain where
 57984    toFun x := ⟨e.symm (x : F),x.property⟩
 57985    map_add' x y := Subtype.ext (e.symm.map_add (x : F) (y : F))
 57986    map_smul' c x := Subtype.ext (e.symm.map_smul c (x : F))
 57987  
 57988  def unitaryPartial (e : E ≃ₗᵢ[ℂ] F) (T : E →ₗ.[ℂ] E) : F →ₗ.[ℂ] F where
 57989    domain := unitaryPartialDomain e T
 57990    toFun := e.toLinearEquiv.toLinearMap.comp (T.toFun.comp (unitaryPartialInput e T))
 57991  
 57992  theorem unitary_partial_domain_iff (e : E ≃ₗᵢ[ℂ] F) (T : E →ₗ.[ℂ] E) (x : F) :
 57993      x∈(unitaryPartial e T).domain ↔ e.symm x∈T.domain := Iff.rfl
 57994  
 57995  theorem unitary_partial_apply (e : E ≃ₗᵢ[ℂ] F) (T : E →ₗ.[ℂ] E)
 57996      (x : (unitaryPartial e T).domain) :
 57997      unitaryPartial e T x=e (T (unitaryPartialInput e T x)) := rfl
 57998  
 57999  theorem unitary_partial_input_coe (e : E ≃ₗᵢ[ℂ] F) (T : E →ₗ.[ℂ] E)
 58000      (x : (unitaryPartial e T).domain) :
 58001      (unitaryPartialInput e T x : E)=e.symm (x : F) := rfl
 58002  
 58003  def unitaryPartialLift (e : E ≃ₗᵢ[ℂ] F) (T : E →ₗ.[ℂ] E) (x : T.domain) :
 58004      (unitaryPartial e T).domain :=
 58005    ⟨e (x : E),by
 58006      change e.symm (e (x : E))∈T.domain
 58007      rw [e.symm_apply_apply]
 58008      exact x.property⟩
 58009  
 58010  theorem unitary_partial_lift_coe (e : E ≃ₗᵢ[ℂ] F) (T : E →ₗ.[ℂ] E) (x : T.domain) :
 58011      (unitaryPartialLift e T x : F)=e (x : E) := rfl
 58012  
 58013  theorem unitary_partial_input_lift (e : E ≃ₗᵢ[ℂ] F) (T : E →ₗ.[ℂ] E) (x : T.domain) :
 58014      unitaryPartialInput e T (unitaryPartialLift e T x)=x := by
 58015    apply Subtype.ext
 58016    exact e.symm_apply_apply (x : E)
 58017  
 58018  theorem unitary_partial_lift_apply (e : E ≃ₗᵢ[ℂ] F) (T : E →ₗ.[ℂ] E) (x : T.domain) :
 58019      unitaryPartial e T (unitaryPartialLift e T x)=e (T x) := by
 58020    rw [unitary_partial_apply,unitary_partial_input_lift]
 58021  
 58022  theorem unitary_partial_graph_iff (e : E ≃ₗᵢ[ℂ] F) (T : E →ₗ.[ℂ] E) (x y : F) :
 58023      (x,y)∈(unitaryPartial e T).graph ↔ (e.symm x,e.symm y)∈T.graph := by
 58024    rw [LinearPMap.mem_graph_iff,LinearPMap.mem_graph_iff]
 58025    constructor
 58026    · rintro ⟨z,hx,hy⟩
 58027      refine ⟨unitaryPartialInput e T z,?_,?_⟩
 58028      · rw [unitary_partial_input_coe,hx]
 58029      · change T (unitaryPartialInput e T z)=e.symm y
 58030        exact (e.symm_apply_apply _).symm.trans (congrArg e.symm hy)
 58031    · rintro ⟨z,hx,hy⟩
 58032      refine ⟨unitaryPartialLift e T z,?_,?_⟩
 58033      · rw [unitary_partial_lift_coe,hx,e.apply_symm_apply]
 58034      · rw [unitary_partial_lift_apply,hy,e.apply_symm_apply]
 58035  
 58036  theorem unitary_partial_domain_dense (e : E ≃ₗᵢ[ℂ] F) (T : E →ₗ.[ℂ] E)
 58037      (hD : Dense (T.domain : Set E)) : Dense ((unitaryPartial e T).domain : Set F) := by
 58038    have hl : (T.domain : Set E) ⊆ e ⁻¹' closure ((unitaryPartial e T).domain : Set F) := by
 58039      intro x hx
 58040      apply subset_closure
 58041      change e.symm (e x)∈T.domain
 58042      rw [e.symm_apply_apply]
 58043      exact hx
 58044    have hc := closure_minimal hl (isClosed_closure.preimage e.continuous)
 58045    rw [hD.closure_eq] at hc
 58046    intro x
 58047    have hh := hc (mem_univ (e.symm x))
 58048    simpa only [mem_preimage,e.apply_symm_apply] using hh
 58049  
 58050  theorem unitary_partial_closed (e : E ≃ₗᵢ[ℂ] F) (T : E →ₗ.[ℂ] E)
 58051      (hT : T.IsClosed) : (unitaryPartial e T).IsClosed := by
 58052    have hg : ((unitaryPartial e T).graph : Set (F×F))=
 58053        (fun p : F×F => (e.symm p.1,e.symm p.2)) ⁻¹' (T.graph : Set (E×E)) := by
 58054      ext p
 58055      exact unitary_partial_graph_iff e T p.1 p.2
 58056    change IsClosed ((unitaryPartial e T).graph : Set (F×F))
 58057    rw [hg]
 58058    exact hT.preimage ((e.symm.continuous.comp continuous_fst).prodMk
 58059      (e.symm.continuous.comp continuous_snd))
 58060  
 58061  theorem unitary_partial_formal_adjoint (e : E ≃ₗᵢ[ℂ] F) (T R : E →ₗ.[ℂ] E)
 58062      (hTR : T.IsFormalAdjoint R) :
 58063      (unitaryPartial e T).IsFormalAdjoint (unitaryPartial e R) := by
 58064    intro x y
 58065    change inner ℂ (e (T (unitaryPartialInput e T x))) (y : F)=
 58066      inner ℂ (x : F) (e (R (unitaryPartialInput e R y)))
 58067    calc
 58068      _=inner ℂ (T (unitaryPartialInput e T x)) (e.symm (y : F)) := by
 58069        rw [←e.inner_map_map (T (unitaryPartialInput e T x)) (e.symm (y : F)),e.apply_symm_apply]
 58070      _=inner ℂ (e.symm (x : F)) (R (unitaryPartialInput e R y)) :=
 58071        hTR (unitaryPartialInput e T x) (unitaryPartialInput e R y)
 58072      _=_ := by
 58073        rw [←e.inner_map_map (e.symm (x : F)) (R (unitaryPartialInput e R y)),e.apply_symm_apply]
 58074  
 58075  theorem selfadjoint_weak_graph [CompleteSpace E] (T : E →ₗ.[ℂ] E) (hD : Dense (T.domain : Set E))
 58076      (hT : IsSelfAdjoint T) (x y : E)
 58077      (hxy : ∀ z : T.domain, inner ℂ y (z : E)=inner ℂ x (T z)) : (x,y)∈T.graph := by
 58078    have hx := LinearPMap.mem_adjoint_domain_of_exists (T := T) x ⟨y,hxy⟩
 58079    have hv := LinearPMap.adjoint_apply_eq (T := T) hD ⟨x,hx⟩ hxy
 58080    have hg : (x,y)∈(LinearPMap.adjoint T).graph := by
 58081      rw [LinearPMap.mem_graph_iff]
 58082      exact ⟨⟨x,hx⟩,rfl,hv⟩
 58083    simpa only [LinearPMap.isSelfAdjoint_def.mp hT] using hg
 58084  
 58085  theorem unitary_partial_selfadjoint [CompleteSpace E] [CompleteSpace F] (e : E ≃ₗᵢ[ℂ] F) (T : E →ₗ.[ℂ] E)
 58086      (hD : Dense (T.domain : Set E)) (hT : IsSelfAdjoint T) :
 58087      IsSelfAdjoint (unitaryPartial e T) := by
 58088    have hd := unitary_partial_domain_dense e T hD
 58089    have hs : T.IsFormalAdjoint T := by
 58090      simpa only [LinearPMap.isSelfAdjoint_def.mp hT] using
 58091        (LinearPMap.adjoint_isFormalAdjoint (T := T) hD)
 58092    have hs' := unitary_partial_formal_adjoint e T T hs
 58093    have ha : LinearPMap.adjoint (unitaryPartial e T)≤unitaryPartial e T := by
 58094      apply LinearPMap.le_of_le_graph
 58095      rintro ⟨x,y⟩ hp
 58096      rw [LinearPMap.mem_graph_iff] at hp
 58097      obtain ⟨u,hu,hv⟩ := hp
 58098      apply (unitary_partial_graph_iff e T x y).mpr
 58099      apply selfadjoint_weak_graph T hD hT
 58100      intro z
 58101      have hh := LinearPMap.adjoint_isFormalAdjoint (T := unitaryPartial e T) hd u
 58102        (unitaryPartialLift e T z)
 58103      have hh' : inner ℂ y (e (z : E))=inner ℂ x (e (T z)) := by
 58104        simpa only [unitary_partial_lift_coe,unitary_partial_lift_apply,hu,hv] using hh
 58105      rw [←e.inner_map_map (e.symm y) (z : E),←e.inner_map_map (e.symm x) (T z)]
 58106      simpa only [e.apply_symm_apply] using hh'
 58107    rw [LinearPMap.isSelfAdjoint_def]
 58108    exact le_antisymm ha (hs'.le_adjoint hd)
 58109  
 58110  theorem unitary_partial_positive (e : E ≃ₗᵢ[ℂ] F) (T : E →ₗ.[ℂ] E)
 58111      (hT : ∀ z : T.domain, 0≤(inner ℂ (z : E) (T z)).re)
 58112      (x : (unitaryPartial e T).domain) :
 58113      0≤(inner ℂ (x : F) (unitaryPartial e T x)).re := by
 58114    have hx : (x : F)=e (unitaryPartialInput e T x : E) := (e.apply_symm_apply (x : F)).symm
 58115    change 0≤(inner ℂ (x : F) (e (T (unitaryPartialInput e T x)))).re
 58116    rw [hx,e.inner_map_map]
 58117    exact hT (unitaryPartialInput e T x)
 58118  
 58119  #print axioms unitaryPartial
 58120  #print axioms unitary_partial_domain_iff
 58121  #print axioms unitary_partial_apply
 58122  #print axioms unitary_partial_input_coe
 58123  #print axioms unitary_partial_lift_coe
 58124  #print axioms unitary_partial_input_lift
 58125  #print axioms unitary_partial_lift_apply
 58126  #print axioms unitary_partial_graph_iff
 58127  #print axioms unitary_partial_domain_dense
 58128  #print axioms unitary_partial_closed
 58129  #print axioms unitary_partial_formal_adjoint
 58130  #print axioms selfadjoint_weak_graph
 58131  #print axioms unitary_partial_selfadjoint
 58132  #print axioms unitary_partial_positive
 58133  end
 58134  end ChatgptAudit.Transport027
 58135  ''',
 58136      "TGLExt/HarmonicEnergyObstruction.lean":
 58137  r'''-- ---------------------------------------------------------------------
 58138  -- PEDRA DA BANCADA CHATGPT — ENTREGA_028 (06/09/2026), transposta em 06/09/2026
 58139  -- Lote 027..028: EQUIVALENCIA UNITARIA entre os GNS de perfis com afinidade positiva e o TRANSPORTE
 58140  --   MODULAR com dominios — Tomita do estado global Phi no Hilbert original (grafo fechado, S, J, Delta,
 58141  --   JS = Delta^{1/2} positivo auto-adjunto), grupo modular fortemente continuo que preserva fator e
 58142  --   estado, instancia nao trivial (perfil gradual: autovalor transportado 5/7); RESPOSTA GLOBAL finita
 58143  --   sem corte (familia de amplitude somavel, fiel), limite conjunto corte/tempo, contraexemplo
 58144  --   HARMONICO (entropia relativa finita com incremento modular e entropia DIVERGENTES);
 58145  --   einstein_from_summable_area_matching (condicional). Estatuto [REAL / INPUT / OPEN]: a lei de area
 58146  --   microscopica NAO foi derivada da torre (controle plano o impede); selecao fisica, H3 dinamico,
 58147  --   assinatura e globalizacao seguem INPUT/OPEN.
 58148  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 20/20 + 20/20; manifestos 231/238;
 58149  --   2/2 auditores da bancada exit 0; recompilacao INDEPENDENTE 16/16, axiomas no trio; guarda de
 58150  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 58151  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 58152  -- ---------------------------------------------------------------------
 58153  import TGLExt.ProfileEntropyLimits
 58154  
 58155  set_option autoImplicit false
 58156  set_option maxHeartbeats 4000000
 58157  namespace ChatgptAudit.Response028
 58158  open Matrix Filter Topology Set TGLExt ChatgptAudit.Micro021
 58159    ChatgptAudit.Profile026 ChatgptAudit.Transport027 ChatgptAudit.Thermal025
 58160  noncomputable section
 58161  
 58162  theorem harmonic_shift_square_summable :
 58163      Summable (fun n => (gradualProfile.w n-1/3)^2) := by
 58164    apply gradual_profile_square_summable.congr
 58165    intro n
 58166    change (1/3-gradualProfile.w n)^2=(gradualProfile.w n-1/3)^2
 58167    ring
 58168  
 58169  theorem harmonic_relative_summable :
 58170      Summable (siteRelativeEntropy thirdThermalReference gradualProfile) :=
 58171    third_relative_sites_summable gradualProfile harmonic_shift_square_summable
 58172  
 58173  theorem harmonic_relative_limit :
 58174      Tendsto (prefixRelativeEntropy thirdThermalReference gradualProfile) atTop
 58175        (𝓝 (profileRelativeTotal thirdThermalReference gradualProfile)) :=
 58176    prefix_relative_tendsto _ _ harmonic_relative_summable
 58177  
 58178  theorem harmonic_shift_diverges :
 58179      Tendsto (fun N => ∑ n∈Finset.range (N+1), (gradualProfile.w n-1/3)) atTop atTop := by
 58180    have hn : ¬Summable (fun n => gradualProfile.w n-1/3) := gradual_profile_diff_not_summable
 58181    have hp : ∀ n, 0 ≤ gradualProfile.w n-1/3 := by
 58182      intro n
 58183      change 0 ≤ gradualProfile.w n-thirdThermalReference.w n
 58184      rw [gradual_profile_diff]
 58185      positivity
 58186    exact ((not_summable_iff_tendsto_nat_atTop_of_nonneg hp).mp hn).comp (tendsto_add_atTop_nat 1)
 58187  
 58188  theorem harmonic_modular_diverges :
 58189      Tendsto (prefixModularIncrement thirdThermalReference gradualProfile) atTop atTop := by
 58190    have h := Tendsto.const_mul_atTop (Real.log_pos (by norm_num : (1:ℝ)<2)) harmonic_shift_diverges
 58191    change Tendsto (fun N => prefixModularIncrement thirdThermalReference gradualProfile N) _ _
 58192    simpa only [third_prefix_modular_formula] using h
 58193  
 58194  theorem harmonic_entropy_diverges :
 58195      Tendsto (prefixEntropyIncrement thirdThermalReference gradualProfile) atTop atTop := by
 58196    apply tendsto_atTop.mpr
 58197    intro b
 58198    filter_upwards [(tendsto_atTop.mp harmonic_modular_diverges)
 58199      (b+profileRelativeTotal thirdThermalReference gradualProfile)] with N hN
 58200    have hD := prefix_relative_le_total _ _ harmonic_relative_summable N
 58201    rw [prefix_entropy_identity]
 58202    linarith only [hN,hD]
 58203  
 58204  theorem harmonic_modular_no_finite_limit (K : ℝ) :
 58205      ¬Tendsto (prefixModularIncrement thirdThermalReference gradualProfile) atTop (𝓝 K) :=
 58206    not_tendsto_nhds_of_tendsto_atTop harmonic_modular_diverges K
 58207  
 58208  theorem harmonic_entropy_no_finite_limit (S : ℝ) :
 58209      ¬Tendsto (prefixEntropyIncrement thirdThermalReference gradualProfile) atTop (𝓝 S) :=
 58210    not_tendsto_nhds_of_tendsto_atTop harmonic_entropy_diverges S
 58211  
 58212  theorem positive_affinity_not_finite_modular :
 58213      ¬(∀ Q : SiteProfile, 0<profileAffinityLimit thirdThermalReference Q →
 58214        ∃ K : ℝ, Tendsto (prefixModularIncrement thirdThermalReference Q) atTop (𝓝 K)) := by
 58215    intro h
 58216    obtain ⟨K,hK⟩ := h gradualProfile gradual_profile_affinity_positive
 58217    exact harmonic_modular_no_finite_limit K hK
 58218  
 58219  theorem finite_relative_not_finite_entropy :
 58220      ∃ Q : SiteProfile, 0<profileAffinityLimit thirdThermalReference Q ∧
 58221        Summable (siteRelativeEntropy thirdThermalReference Q) ∧
 58222        (∀ S : ℝ, ¬Tendsto (prefixEntropyIncrement thirdThermalReference Q) atTop (𝓝 S)) :=
 58223    ⟨gradualProfile,gradual_profile_affinity_positive,harmonic_relative_summable,harmonic_entropy_no_finite_limit⟩
 58224  
 58225  #print axioms harmonic_shift_square_summable
 58226  #print axioms harmonic_relative_summable
 58227  #print axioms harmonic_relative_limit
 58228  #print axioms harmonic_shift_diverges
 58229  #print axioms harmonic_modular_diverges
 58230  #print axioms harmonic_entropy_diverges
 58231  #print axioms harmonic_modular_no_finite_limit
 58232  #print axioms harmonic_entropy_no_finite_limit
 58233  #print axioms positive_affinity_not_finite_modular
 58234  #print axioms finite_relative_not_finite_entropy
 58235  end
 58236  end ChatgptAudit.Response028
 58237  ''',
 58238      "TGLExt/ProfileEntropyLimits.lean":
 58239  r'''-- ---------------------------------------------------------------------
 58240  -- PEDRA DA BANCADA CHATGPT — ENTREGA_028 (06/09/2026), transposta em 06/09/2026
 58241  -- Lote 027..028: EQUIVALENCIA UNITARIA entre os GNS de perfis com afinidade positiva e o TRANSPORTE
 58242  --   MODULAR com dominios — Tomita do estado global Phi no Hilbert original (grafo fechado, S, J, Delta,
 58243  --   JS = Delta^{1/2} positivo auto-adjunto), grupo modular fortemente continuo que preserva fator e
 58244  --   estado, instancia nao trivial (perfil gradual: autovalor transportado 5/7); RESPOSTA GLOBAL finita
 58245  --   sem corte (familia de amplitude somavel, fiel), limite conjunto corte/tempo, contraexemplo
 58246  --   HARMONICO (entropia relativa finita com incremento modular e entropia DIVERGENTES);
 58247  --   einstein_from_summable_area_matching (condicional). Estatuto [REAL / INPUT / OPEN]: a lei de area
 58248  --   microscopica NAO foi derivada da torre (controle plano o impede); selecao fisica, H3 dinamico,
 58249  --   assinatura e globalizacao seguem INPUT/OPEN.
 58250  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 20/20 + 20/20; manifestos 231/238;
 58251  --   2/2 auditores da bancada exit 0; recompilacao INDEPENDENTE 16/16, axiomas no trio; guarda de
 58252  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 58253  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 58254  -- ---------------------------------------------------------------------
 58255  import TGLExt.RelativeEntropyProductBounds
 58256  
 58257  set_option autoImplicit false
 58258  set_option maxHeartbeats 4000000
 58259  namespace ChatgptAudit.Response028
 58260  open Matrix Filter Topology Set TGLExt ChatgptAudit.Micro021
 58261    ChatgptAudit.Profile026 ChatgptAudit.Transport027 ChatgptAudit.Thermal025
 58262  noncomputable section
 58263  
 58264  def siteRelativeEntropy (P Q : SiteProfile) (n : ℕ) : ℝ :=
 58265    diagonalRelativeEntropy (siteW (Q.w n)) (siteW (P.w n))
 58266  
 58267  def prefixRelativeEntropy (P Q : SiteProfile) (N : ℕ) : ℝ :=
 58268    diagonalRelativeEntropy (towerW Q N) (towerW P N)
 58269  
 58270  def prefixModularIncrement (P Q : SiteProfile) (N : ℕ) : ℝ :=
 58271    modularIncrement (towerW P N) (towerW Q N)
 58272  
 58273  def prefixEntropyIncrement (P Q : SiteProfile) (N : ℕ) : ℝ :=
 58274    finiteEntropy (towerW Q N)-finiteEntropy (towerW P N)
 58275  
 58276  def profileRelativeTotal (P Q : SiteProfile) : ℝ := ∑' n, siteRelativeEntropy P Q n
 58277  
 58278  theorem site_relative_nonnegative (P Q : SiteProfile) (n : ℕ) :
 58279      0 ≤ siteRelativeEntropy P Q n :=
 58280    diagonal_relative_nonnegative _ _ (siteW_pos (P.pos n) (P.lt_one n))
 58281      (siteW_pos (Q.pos n) (Q.lt_one n)) (siteW_sum _) (siteW_sum _)
 58282  
 58283  theorem prefix_relative_nonnegative (P Q : SiteProfile) (N : ℕ) :
 58284      0≤prefixRelativeEntropy P Q N :=
 58285    diagonal_relative_nonnegative _ _ (towerW_pos P N) (towerW_pos Q N)
 58286      (towerW_sum P N) (towerW_sum Q N)
 58287  
 58288  theorem prefix_relative_succ (P Q : SiteProfile) (N : ℕ) :
 58289      prefixRelativeEntropy P Q (N+1)=prefixRelativeEntropy P Q N+siteRelativeEntropy P Q (N+1) := by
 58290    change diagonalRelativeEntropy
 58291      (productWeights (towerW Q N) (siteW (Q.w (N+1))))
 58292      (productWeights (towerW P N) (siteW (P.w (N+1))))=_
 58293    exact relative_entropy_product _ _ _ _ (towerW_pos P N)
 58294      (siteW_pos (P.pos _) (P.lt_one _)) (towerW_sum P N) (siteW_sum _)
 58295      (towerW_sum Q N) (siteW_sum _)
 58296  
 58297  theorem prefix_relative_sum (P Q : SiteProfile) (N : ℕ) :
 58298      prefixRelativeEntropy P Q N=∑ n∈Finset.range (N+1), siteRelativeEntropy P Q n := by
 58299    induction N with
 58300    | zero => simp [prefixRelativeEntropy,siteRelativeEntropy,towerW]
 58301    | succ N ih => rw [prefix_relative_succ,Finset.sum_range_succ,ih]
 58302  
 58303  theorem prefix_modular_succ (P Q : SiteProfile) (N : ℕ) :
 58304      prefixModularIncrement P Q (N+1)=prefixModularIncrement P Q N+
 58305        modularIncrement (siteW (P.w (N+1))) (siteW (Q.w (N+1))) := by
 58306    change modularIncrement
 58307      (productWeights (towerW P N) (siteW (P.w (N+1))))
 58308      (productWeights (towerW Q N) (siteW (Q.w (N+1))))=_
 58309    exact modular_increment_product _ _ _ _ (towerW_pos P N)
 58310      (siteW_pos (P.pos _) (P.lt_one _)) (towerW_sum P N) (siteW_sum _)
 58311      (towerW_sum Q N) (siteW_sum _)
 58312  
 58313  theorem prefix_modular_sum (P Q : SiteProfile) (N : ℕ) :
 58314      prefixModularIncrement P Q N=
 58315        ∑ n∈Finset.range (N+1), modularIncrement (siteW (P.w n)) (siteW (Q.w n)) := by
 58316    induction N with
 58317    | zero => simp [prefixModularIncrement,towerW]
 58318    | succ N ih => rw [prefix_modular_succ,Finset.sum_range_succ,ih]
 58319  
 58320  theorem prefix_entropy_identity (P Q : SiteProfile) (N : ℕ) :
 58321      prefixEntropyIncrement P Q N=prefixModularIncrement P Q N-prefixRelativeEntropy P Q N := by
 58322    unfold prefixEntropyIncrement prefixModularIncrement prefixRelativeEntropy
 58323    rw [relative_entropy_identity]
 58324    ring
 58325  
 58326  theorem prefix_relative_tendsto (P Q : SiteProfile)
 58327      (hs : Summable (siteRelativeEntropy P Q)) :
 58328      Tendsto (prefixRelativeEntropy P Q) atTop (𝓝 (profileRelativeTotal P Q)) := by
 58329    have h := hs.hasSum.tendsto_sum_nat.comp (tendsto_add_atTop_nat 1)
 58330    change Tendsto (fun N => prefixRelativeEntropy P Q N) _ _
 58331    simpa only [Function.comp_def,prefix_relative_sum,profileRelativeTotal] using h
 58332  
 58333  theorem prefix_relative_le_total (P Q : SiteProfile)
 58334      (hs : Summable (siteRelativeEntropy P Q)) (N : ℕ) :
 58335      prefixRelativeEntropy P Q N≤profileRelativeTotal P Q := by
 58336    rw [prefix_relative_sum]
 58337    exact hs.sum_le_tsum (Finset.range (N+1)) (fun n _ => site_relative_nonnegative P Q n)
 58338  
 58339  theorem profile_relative_total_nonnegative (P Q : SiteProfile) :
 58340      0≤profileRelativeTotal P Q := tsum_nonneg (site_relative_nonnegative P Q)
 58341  
 58342  theorem third_relative_sites_summable (Q : SiteProfile)
 58343      (hs : Summable (fun n => (Q.w n-1/3)^2)) :
 58344      Summable (siteRelativeEntropy thirdThermalReference Q) :=
 58345    Summable.of_nonneg_of_le (site_relative_nonnegative _ _)
 58346      (fun n => (third_binary_relative_bound (Q.w n) (Q.pos n) (Q.lt_one n)).2)
 58347      (hs.mul_left (9/2))
 58348  
 58349  theorem third_relative_total_bound (Q : SiteProfile)
 58350      (hs : Summable (fun n => (Q.w n-1/3)^2)) :
 58351      profileRelativeTotal thirdThermalReference Q≤(9/2)*∑' n, (Q.w n-1/3)^2 := by
 58352    have h := (third_relative_sites_summable Q hs).tsum_le_tsum
 58353      (fun n => (third_binary_relative_bound (Q.w n) (Q.pos n) (Q.lt_one n)).2)
 58354      (hs.mul_left (9/2))
 58355    simpa only [profileRelativeTotal,siteRelativeEntropy,thirdThermalReference,tsum_mul_left] using h
 58356  
 58357  theorem third_prefix_modular_formula (Q : SiteProfile) (N : ℕ) :
 58358      prefixModularIncrement thirdThermalReference Q N=
 58359        Real.log 2*(∑ n∈Finset.range (N+1), (Q.w n-1/3)) := by
 58360    rw [prefix_modular_sum,Finset.mul_sum]
 58361    apply Finset.sum_congr rfl
 58362    intro n _
 58363    change modularIncrement (siteW (1/3)) (siteW (Q.w n))=_
 58364    rw [third_binary_modular_increment]
 58365    ring
 58366  
 58367  theorem third_prefix_modular_tendsto (Q : SiteProfile)
 58368      (hs : Summable (fun n => Q.w n-1/3)) :
 58369      Tendsto (prefixModularIncrement thirdThermalReference Q) atTop
 58370        (𝓝 (Real.log 2*∑' n, (Q.w n-1/3))) := by
 58371    have h := (hs.hasSum.tendsto_sum_nat.comp (tendsto_add_atTop_nat 1)).const_mul (Real.log 2)
 58372    change Tendsto (fun N => prefixModularIncrement thirdThermalReference Q N) _ _
 58373    simpa only [Function.comp_def,third_prefix_modular_formula] using h
 58374  
 58375  theorem prefix_entropy_tendsto (P Q : SiteProfile) (K : ℝ)
 58376      (hK : Tendsto (prefixModularIncrement P Q) atTop (𝓝 K))
 58377      (hD : Summable (siteRelativeEntropy P Q)) :
 58378      Tendsto (prefixEntropyIncrement P Q) atTop (𝓝 (K-profileRelativeTotal P Q)) := by
 58379    have h := hK.sub (prefix_relative_tendsto P Q hD)
 58380    change Tendsto (fun N => prefixEntropyIncrement P Q N) _ _
 58381    simpa only [prefix_entropy_identity] using h
 58382  
 58383  #print axioms site_relative_nonnegative
 58384  #print axioms prefix_relative_nonnegative
 58385  #print axioms prefix_relative_succ
 58386  #print axioms prefix_relative_sum
 58387  #print axioms prefix_modular_succ
 58388  #print axioms prefix_modular_sum
 58389  #print axioms prefix_entropy_identity
 58390  #print axioms prefix_relative_tendsto
 58391  #print axioms prefix_relative_le_total
 58392  #print axioms profile_relative_total_nonnegative
 58393  #print axioms third_relative_sites_summable
 58394  #print axioms third_relative_total_bound
 58395  #print axioms third_prefix_modular_formula
 58396  #print axioms third_prefix_modular_tendsto
 58397  #print axioms prefix_entropy_tendsto
 58398  end
 58399  end ChatgptAudit.Response028
 58400  ''',
 58401      "TGLExt/RelativeEntropyProductBounds.lean":
 58402  r'''-- ---------------------------------------------------------------------
 58403  -- PEDRA DA BANCADA CHATGPT — ENTREGA_028 (06/09/2026), transposta em 06/09/2026
 58404  -- Lote 027..028: EQUIVALENCIA UNITARIA entre os GNS de perfis com afinidade positiva e o TRANSPORTE
 58405  --   MODULAR com dominios — Tomita do estado global Phi no Hilbert original (grafo fechado, S, J, Delta,
 58406  --   JS = Delta^{1/2} positivo auto-adjunto), grupo modular fortemente continuo que preserva fator e
 58407  --   estado, instancia nao trivial (perfil gradual: autovalor transportado 5/7); RESPOSTA GLOBAL finita
 58408  --   sem corte (familia de amplitude somavel, fiel), limite conjunto corte/tempo, contraexemplo
 58409  --   HARMONICO (entropia relativa finita com incremento modular e entropia DIVERGENTES);
 58410  --   einstein_from_summable_area_matching (condicional). Estatuto [REAL / INPUT / OPEN]: a lei de area
 58411  --   microscopica NAO foi derivada da torre (controle plano o impede); selecao fisica, H3 dinamico,
 58412  --   assinatura e globalizacao seguem INPUT/OPEN.
 58413  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 20/20 + 20/20; manifestos 231/238;
 58414  --   2/2 auditores da bancada exit 0; recompilacao INDEPENDENTE 16/16, axiomas no trio; guarda de
 58415  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 58416  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 58417  -- ---------------------------------------------------------------------
 58418  import TGLExt.ProfileTransportControls
 58419  import Mathlib.Topology.Algebra.InfiniteSum.Real
 58420  
 58421  set_option autoImplicit false
 58422  set_option maxHeartbeats 4000000
 58423  namespace ChatgptAudit.Response028
 58424  open Matrix Filter Topology Set TGLExt ChatgptAudit.Micro021
 58425    ChatgptAudit.Profile026 ChatgptAudit.Transport027 ChatgptAudit.Thermal025
 58426  noncomputable section
 58427  variable {ι κ : Type} [Fintype ι] [Fintype κ]
 58428  
 58429  theorem relative_atom_lower (p q : ℝ) (hp : 0<p) (hq : 0<q) :
 58430      q-p≤q*(Real.log q-Real.log p) := by
 58431    have h := mul_le_mul_of_nonneg_left
 58432      (Real.log_le_sub_one_of_pos (div_pos hp hq)) hq.le
 58433    rw [Real.log_div (ne_of_gt hp) (ne_of_gt hq)] at h
 58434    have he : q*(p/q-1)=p-q := by field_simp
 58435    rw [he] at h
 58436    nlinarith only [h]
 58437  
 58438  theorem relative_atom_upper (p q : ℝ) (hp : 0<p) (hq : 0<q) :
 58439      q*(Real.log q-Real.log p)≤(q-p)+(q-p)^2/p := by
 58440    have h := mul_le_mul_of_nonneg_left
 58441      (Real.log_le_sub_one_of_pos (div_pos hq hp)) hq.le
 58442    rw [Real.log_div (ne_of_gt hq) (ne_of_gt hp)] at h
 58443    have he : q*(q/p-1)=(q-p)+(q-p)^2/p := by field_simp; ring
 58444    rwa [he] at h
 58445  
 58446  theorem diagonal_relative_nonnegative (p q : ι → ℝ)
 58447      (hp : ∀ i, 0<p i) (hq : ∀ i, 0<q i)
 58448      (sp : ∑ i, p i=1) (sq : ∑ i, q i=1) :
 58449      0≤diagonalRelativeEntropy q p := by
 58450    have h := Finset.sum_le_sum (s := Finset.univ) (fun i _ => relative_atom_lower (p i) (q i) (hp i) (hq i))
 58451    simpa only [Finset.sum_sub_distrib,sp,sq,sub_self,diagonalRelativeEntropy] using h
 58452  
 58453  theorem diagonal_relative_upper (p q : ι → ℝ)
 58454      (hp : ∀ i, 0<p i) (hq : ∀ i, 0<q i)
 58455      (sp : ∑ i, p i=1) (sq : ∑ i, q i=1) :
 58456      diagonalRelativeEntropy q p≤∑ i, (q i-p i)^2/p i := by
 58457    have h := Finset.sum_le_sum (s := Finset.univ) (fun i _ => relative_atom_upper (p i) (q i) (hp i) (hq i))
 58458    simpa only [Finset.sum_add_distrib,Finset.sum_sub_distrib,sp,sq,sub_self,zero_add,
 58459      diagonalRelativeEntropy] using h
 58460  
 58461  def referenceEnergy (p r : ι → ℝ) : ℝ := ∑ i, r i*(-Real.log (p i))
 58462  
 58463  theorem modular_increment_energy (p r : ι → ℝ) :
 58464      modularIncrement p r=referenceEnergy p r-finiteEntropy p := by
 58465    unfold modularIncrement referenceEnergy finiteEntropy entropyAtom
 58466    rw [←Finset.sum_sub_distrib]
 58467    apply Finset.sum_congr rfl
 58468    intro i _
 58469    ring
 58470  
 58471  theorem reference_energy_product (p r : ι → ℝ) (q s : κ → ℝ)
 58472      (hp : ∀ i, 0<p i) (hq : ∀ j, 0<q j)
 58473      (sr : ∑ i, r i=1) (ss : ∑ j, s j=1) :
 58474      referenceEnergy (productWeights p q) (productWeights r s)=
 58475        referenceEnergy p r+referenceEnergy q s := by
 58476    unfold referenceEnergy
 58477    simp only [productWeights,Fintype.sum_prod_type]
 58478    have he : ∀ i j, r i*s j*(-Real.log (p i*q j))=
 58479        s j*(r i*(-Real.log (p i)))+r i*(s j*(-Real.log (q j))) := by
 58480      intro i j
 58481      rw [Real.log_mul (ne_of_gt (hp i)) (ne_of_gt (hq j))]
 58482      ring
 58483    simp_rw [he]
 58484    simp only [Finset.sum_add_distrib,←Finset.sum_mul,←Finset.mul_sum,sr,ss,one_mul]
 58485  
 58486  theorem modular_increment_product (p r : ι → ℝ) (q s : κ → ℝ)
 58487      (hp : ∀ i, 0<p i) (hq : ∀ j, 0<q j)
 58488      (sp : ∑ i, p i=1) (sq : ∑ j, q j=1)
 58489      (sr : ∑ i, r i=1) (ss : ∑ j, s j=1) :
 58490      modularIncrement (productWeights p q) (productWeights r s)=
 58491        modularIncrement p r+modularIncrement q s := by
 58492    rw [modular_increment_energy,reference_energy_product p r q s hp hq sr ss,
 58493      finiteEntropy_product p q sp sq,modular_increment_energy,modular_increment_energy]
 58494    ring
 58495  
 58496  theorem relative_entropy_product (p r : ι → ℝ) (q s : κ → ℝ)
 58497      (hp : ∀ i, 0<p i) (hq : ∀ j, 0<q j)
 58498      (sp : ∑ i, p i=1) (sq : ∑ j, q j=1)
 58499      (sr : ∑ i, r i=1) (ss : ∑ j, s j=1) :
 58500      diagonalRelativeEntropy (productWeights r s) (productWeights p q)=
 58501        diagonalRelativeEntropy r p+diagonalRelativeEntropy s q := by
 58502    rw [relative_entropy_identity,modular_increment_product p r q s hp hq sp sq sr ss,
 58503      finiteEntropy_product r s sr ss,finiteEntropy_product p q sp sq,
 58504      relative_entropy_identity,relative_entropy_identity]
 58505    ring
 58506  
 58507  theorem third_binary_modular_increment (q : ℝ) :
 58508      modularIncrement (siteW (1/3)) (siteW q)=(q-1/3)*Real.log 2 := by
 58509    have he : Real.log (2/3:ℝ)=Real.log 2+Real.log (1/3:ℝ) := by
 58510      rw [←Real.log_mul (by norm_num : (2:ℝ)≠0) (by norm_num : (1/3:ℝ)≠0)]
 58511      norm_num
 58512    norm_num [modularIncrement,siteW,Fin.sum_univ_two]
 58513    rw [he]
 58514    ring
 58515  
 58516  theorem third_binary_relative_bound (q : ℝ) (hq0 : 0<q) (hq1 : q<1) :
 58517      0≤diagonalRelativeEntropy (siteW q) (siteW (1/3)) ∧
 58518        diagonalRelativeEntropy (siteW q) (siteW (1/3))≤(9/2)*(q-1/3)^2 := by
 58519    constructor
 58520    · exact diagonal_relative_nonnegative _ _ (siteW_pos (by norm_num) (by norm_num))
 58521        (siteW_pos hq0 hq1) (siteW_sum _) (siteW_sum _)
 58522    · have h := diagonal_relative_upper (siteW (1/3)) (siteW q)
 58523        (siteW_pos (by norm_num) (by norm_num)) (siteW_pos hq0 hq1) (siteW_sum _) (siteW_sum _)
 58524      have he : (∑ i : Fin 2, (siteW q i-siteW (1/3) i)^2/siteW (1/3) i)=(9/2)*(q-1/3)^2 := by
 58525        norm_num [siteW,Fin.sum_univ_two]
 58526        ring
 58527      rwa [he] at h
 58528  
 58529  #print axioms relative_atom_lower
 58530  #print axioms relative_atom_upper
 58531  #print axioms diagonal_relative_nonnegative
 58532  #print axioms diagonal_relative_upper
 58533  #print axioms modular_increment_energy
 58534  #print axioms reference_energy_product
 58535  #print axioms modular_increment_product
 58536  #print axioms relative_entropy_product
 58537  #print axioms third_binary_modular_increment
 58538  #print axioms third_binary_relative_bound
 58539  end
 58540  end ChatgptAudit.Response028
 58541  ''',
 58542      "TGLExt/SummableGravityBridge.lean":
 58543  r'''-- ---------------------------------------------------------------------
 58544  -- PEDRA DA BANCADA CHATGPT — ENTREGA_028 (06/09/2026), transposta em 06/09/2026
 58545  -- Lote 027..028: EQUIVALENCIA UNITARIA entre os GNS de perfis com afinidade positiva e o TRANSPORTE
 58546  --   MODULAR com dominios — Tomita do estado global Phi no Hilbert original (grafo fechado, S, J, Delta,
 58547  --   JS = Delta^{1/2} positivo auto-adjunto), grupo modular fortemente continuo que preserva fator e
 58548  --   estado, instancia nao trivial (perfil gradual: autovalor transportado 5/7); RESPOSTA GLOBAL finita
 58549  --   sem corte (familia de amplitude somavel, fiel), limite conjunto corte/tempo, contraexemplo
 58550  --   HARMONICO (entropia relativa finita com incremento modular e entropia DIVERGENTES);
 58551  --   einstein_from_summable_area_matching (condicional). Estatuto [REAL / INPUT / OPEN]: a lei de area
 58552  --   microscopica NAO foi derivada da torre (controle plano o impede); selecao fisica, H3 dinamico,
 58553  --   assinatura e globalizacao seguem INPUT/OPEN.
 58554  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 20/20 + 20/20; manifestos 231/238;
 58555  --   2/2 auditores da bancada exit 0; recompilacao INDEPENDENTE 16/16, axiomas no trio; guarda de
 58556  --   colisao estatica no ROOT; enunciados lidos. Transposicao MECANICA (cabecalho + prefixo TGLExt.).
 58557  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 58558  -- ---------------------------------------------------------------------
 58559  import TGLExt.UniformQuadraticResponse
 58560  
 58561  set_option autoImplicit false
 58562  set_option maxHeartbeats 6000000
 58563  namespace ChatgptAudit.Response028
 58564  open Matrix Filter Topology Set TGLExt ChatgptAudit.Micro021 ChatgptAudit.Coherent023
 58565    ChatgptAudit.Flow019 ChatgptAudit.Flow020
 58566  open scoped ContDiff Matrix.Norms.Elementwise
 58567  noncomputable section
 58568  
 58569  def amplitudeCoupling (b : SummableAmplitude) : ℝ := Real.log 2*amplitudeMass b/Real.pi
 58570  
 58571  def amplitudeHeatDefect (b : SummableAmplitude) (frequency rate : ℝ) (heat : ℝ → ℝ) (t : ℝ) : ℝ :=
 58572    heat t-rate/(2*Real.pi)*amplitudeModularIncrement b (frequency*t)
 58573  
 58574  def amplitudeAreaDefect (b : SummableAmplitude) (frequency eta : ℝ) (area : ℝ → ℝ) (t : ℝ) : ℝ :=
 58575    amplitudeEntropyIncrement b (frequency*t)-eta*(area t-area 0)
 58576  
 58577  theorem amplitude_coupling_nonnegative (b : SummableAmplitude) : 0 ≤ amplitudeCoupling b :=
 58578    div_nonneg (mul_nonneg (Real.log_pos (by norm_num : (1:ℝ)<2)).le
 58579      (amplitude_mass_nonnegative b)) Real.pi_pos.le
 58580  
 58581  theorem amplitude_response_null_stress (b : SummableAmplitude) (g gInv : Tensor4) (w d : Coordinate4)
 58582      (hn : tensorQuad g d=0) :
 58583      amplitudeResponse b (covectorRead w d)=
 58584        -Real.pi*tensorQuad (covectorStress g gInv w (amplitudeCoupling b)) d := by
 58585    rw [covector_stress_null _ _ _ _ _ hn]
 58586    unfold amplitudeResponse amplitudeCoupling
 58587    field_simp [Real.pi_ne_zero]
 58588  
 58589  theorem amplitude_heat_defect_limit (b : SummableAmplitude) (frequency rate : ℝ)
 58590      (heat : ℝ → ℝ) (coefficient : ℝ)
 58591      (hq : Tendsto (fun t => heat t/t^2) (𝓝[<] 0) (𝓝 coefficient)) :
 58592      Tendsto (fun t => amplitudeHeatDefect b frequency rate heat t/t^2) (𝓝[<] 0)
 58593        (𝓝 (coefficient-rate/(2*Real.pi)*amplitudeResponse b frequency)) := by
 58594    have h := hq.sub ((amplitude_modular_quadratic_limit b frequency).const_mul (rate/(2*Real.pi)))
 58595    have he : (fun t => amplitudeHeatDefect b frequency rate heat t/t^2)=
 58596        (fun t => heat t/t^2-rate/(2*Real.pi)*(amplitudeModularIncrement b (frequency*t)/t^2)) := by
 58597      funext t
 58598      unfold amplitudeHeatDefect
 58599      ring
 58600    rw [he]
 58601    exact h
 58602  
 58603  theorem amplitude_heat_matching
 58604      {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4} {x d : Coordinate4}
 58605      (P : EquilibriumScreenData U g Gamma x d) (gInv : TensorField4) (w : CovectorField4)
 58606      (b : SummableAmplitude) (rate : ℝ) (hU : IsOpen U) (hg : SmoothMatrixOn U g)
 58607      (hT : ∀ i j, DifferentiableOn ℝ (fun y => covectorStressField g gInv w (amplitudeCoupling b) y i j) U)
 58608      (hn : tensorQuad (g x) d=0) :
 58609      Tendsto (fun t => amplitudeHeatDefect b (covectorRead (w x) d) rate
 58610        (constructedHeat P (covectorStressField g gInv w (amplitudeCoupling b)) rate hU hg hT) t/t^2)
 58611        (𝓝[<] 0) (𝓝 0) := by
 58612    let T := covectorStressField g gInv w (amplitudeCoupling b)
 58613    have he : amplitudeResponse b (covectorRead (w x) d)= -Real.pi*tensorQuad (T x) d :=
 58614      amplitude_response_null_stress b (g x) (gInv x) (w x) d hn
 58615    have h := amplitude_heat_defect_limit b (covectorRead (w x) d) rate
 58616      (constructedHeat P T rate hU hg hT) (-rate*tensorQuad (T x) d/2)
 58617      (constructed_heat_quadratic_limit P T rate hU hg hT)
 58618    rw [he] at h
 58619    have hz : -rate*tensorQuad (T x) d/2-rate/(2*Real.pi)*(-Real.pi*tensorQuad (T x) d)=0 := by
 58620      field_simp [Real.pi_ne_zero]
 58621      ring
 58622    rwa [hz] at h
 58623  
 58624  theorem amplitude_area_defect_limit
 58625      {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4} {x d : Coordinate4}
 58626      (P : EquilibriumScreenData U g Gamma x d) (b : SummableAmplitude) (frequency eta : ℝ)
 58627      (hU : IsOpen U) (hg : SmoothMatrixOn U g) (hG : SmoothConnectionOn U Gamma)
 58628      (ht : ∀ i j k, Gamma x i k j=Gamma x j k i) :
 58629      Tendsto (fun t => amplitudeAreaDefect b frequency eta
 58630        (inducedArea g P.curve P.screen.vectors) t/t^2) (𝓝[<] 0)
 58631        (𝓝 (amplitudeResponse b frequency+eta*tensorQuad (coordinateRicci Gamma x) d/2)) := by
 58632    let A := inducedArea g P.curve P.screen.vectors
 58633    have hA0 : A 0=1 := equilibrium_screen_area_initial _ _ _ _ _ P
 58634    have hA : Tendsto (fun t => (A t-A 0)/t^2) (𝓝[<] 0)
 58635        (𝓝 (-tensorQuad (coordinateRicci Gamma x) d/2)) := by
 58636      rw [hA0]
 58637      exact screen_area_quadratic_limit U hU g Gamma hg hG x d P ht
 58638    have h := (amplitude_entropy_quadratic_limit b frequency).sub (hA.const_mul eta)
 58639    have he : (fun t => amplitudeAreaDefect b frequency eta A t/t^2)=
 58640        (fun t => amplitudeEntropyIncrement b (frequency*t)/t^2-eta*((A t-A 0)/t^2)) := by
 58641      funext t
 58642      unfold amplitudeAreaDefect
 58643      ring
 58644    have hc : amplitudeResponse b frequency-eta*(-tensorQuad (coordinateRicci Gamma x) d/2)=
 58645        amplitudeResponse b frequency+eta*tensorQuad (coordinateRicci Gamma x) d/2 := by ring
 58646    rw [hc] at h
 58647    change Tendsto (fun t => amplitudeAreaDefect b frequency eta A t/t^2) _ _
 58648    rw [he]
 58649    exact h
 58650  
 58651  theorem amplitude_area_matching_iff_ricci
 58652      {U : Set Coordinate4} {g : TensorField4} {Gamma : ConnectionField4} {x d : Coordinate4}
 58653      (P : EquilibriumScreenData U g Gamma x d) (gInv : TensorField4) (w : CovectorField4)
````
