<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 63 de 542 · reading edition, part 63 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 80.154 a 81.611 do um.py; bytes [4479876, 4549622) da fonte (o original exato desta faixa: `curl -L -r 4479876-4549621 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0062.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0064.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0063.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 80154  set_option maxHeartbeats 2000000
 80155  
 80156  namespace ChatgptAudit
 80157  open TGLExt Filter Topology
 80158  noncomputable section
 80159  variable {P : SiteProfile}
 80160  
 80161  /-- A condição fraca usa apenas os andares, mas testa x e y em todo H. -/
 80162  def WeakModulatorPair (P : SiteProfile) (x y : TowerHilbert P) : Prop :=
 80163    ∀ (N : ℕ) (b : levelSpace P N),
 80164      inner ℂ (b : TowerHilbert P) y =
 80165        inner ℂ (closedModulatorCandidate P ⟨b, levelSpace_mem_domain b.property⟩) x
 80166  
 80167  theorem modulator_weak_pair (x : closedTomitaDomain P) :
 80168      WeakModulatorPair P x (closedModulatorCandidate P x) :=
 80169    fun _ b => modulator_pairing_level x b
 80170  
 80171  theorem weak_pair_projects {x y : TowerHilbert P} (h : WeakModulatorPair P x y) (N : ℕ) :
 80172      closedModulatorCandidate P ⟨levelProject P N x,
 80173        levelSpace_mem_domain (levelProject_mem N x)⟩ = levelProject P N y := by
 80174    let z : closedTomitaDomain P :=
 80175      ⟨levelProject P N x, levelSpace_mem_domain (levelProject_mem N x)⟩
 80176    have hz : closedModulatorCandidate P z ∈ levelSpace P N :=
 80177      modulator_preserves_level z (levelProject_mem N x)
 80178    let b : levelSpace P N :=
 80179      ⟨closedModulatorCandidate P z - levelProject P N y,
 80180        (levelSpace P N).sub_mem hz (levelProject_mem N y)⟩
 80181    have hbA := modulator_preserves_level
 80182      (⟨b, levelSpace_mem_domain b.property⟩ : closedTomitaDomain P) b.property
 80183    have hi : inner ℂ (b : TowerHilbert P) (closedModulatorCandidate P z) =
 80184        inner ℂ (b : TowerHilbert P) (levelProject P N y) := by
 80185      calc
 80186        _ = inner ℂ (closedModulatorCandidate P ⟨b, levelSpace_mem_domain b.property⟩)
 80187            (levelProject P N x) := modulator_pairing_level z b
 80188        _ = inner ℂ (closedModulatorCandidate P ⟨b, levelSpace_mem_domain b.property⟩) x :=
 80189          levelProject_inner hbA x
 80190        _ = inner ℂ (b : TowerHilbert P) y := (h N b).symm
 80191        _ = _ := (levelProject_inner b.property y).symm
 80192    apply sub_eq_zero.mp
 80193    apply (inner_self_eq_zero (𝕜 := ℂ)).mp
 80194    change inner ℂ (b : TowerHilbert P)
 80195      (closedModulatorCandidate P z - levelProject P N y) = 0
 80196    rw [inner_sub_right, hi, sub_self]
 80197  
 80198  theorem weak_pair_mem_graph {x y : TowerHilbert P} (h : WeakModulatorPair P x y) :
 80199      (x, y) ∈ (closedModulatorCandidate P).graph := by
 80200    apply (modulatorCandidate_is_closed (P := P)).mem_of_tendsto
 80201      ((levelProject_tendsto x).prodMk_nhds (levelProject_tendsto y))
 80202    filter_upwards with N
 80203    change (levelProject P N x, levelProject P N y) ∈ (closedModulatorCandidate P).graph
 80204    rw [LinearPMap.mem_graph_iff]
 80205    exact ⟨⟨levelProject P N x, levelSpace_mem_domain (levelProject_mem N x)⟩,
 80206      rfl, weak_pair_projects h N⟩
 80207  
 80208  theorem modulator_graph_iff_weak (x y : TowerHilbert P) :
 80209      (x, y) ∈ (closedModulatorCandidate P).graph ↔ WeakModulatorPair P x y := by
 80210    constructor
 80211    · intro h
 80212      rw [LinearPMap.mem_graph_iff] at h
 80213      obtain ⟨z, hx, hy⟩ := h
 80214      dsimp only at hx hy
 80215      rw [← hx, ← hy]
 80216      exact modulator_weak_pair z
 80217    · exact weak_pair_mem_graph
 80218  
 80219  theorem modulator_projection_commutes (x : closedTomitaDomain P) (N : ℕ) :
 80220      closedModulatorCandidate P ⟨levelProject P N x,
 80221        levelSpace_mem_domain (levelProject_mem N (x : TowerHilbert P))⟩ =
 80222          levelProject P N (closedModulatorCandidate P x) :=
 80223    weak_pair_projects (modulator_weak_pair x) N
 80224  
 80225  theorem modulator_is_symmetric :
 80226      (closedModulatorCandidate P).IsFormalAdjoint (closedModulatorCandidate P) := by
 80227    intro x y
 80228    have heq (N : ℕ) :
 80229        inner ℂ (levelProject P N (closedModulatorCandidate P x)) (y : TowerHilbert P) =
 80230          inner ℂ (levelProject P N (x : TowerHilbert P)) (closedModulatorCandidate P y) := by
 80231      rw [← modulator_projection_commutes x N]
 80232      exact (modulator_pairing_level y
 80233        ⟨levelProject P N (x : TowerHilbert P), levelProject_mem N (x : TowerHilbert P)⟩).symm
 80234    have hleft := (levelProject_tendsto (closedModulatorCandidate P x)).inner
 80235      (𝕜 := ℂ) (tendsto_const_nhds (x := (y : TowerHilbert P)))
 80236    have hright := (levelProject_tendsto (x : TowerHilbert P)).inner
 80237      (𝕜 := ℂ) (tendsto_const_nhds (x := closedModulatorCandidate P y))
 80238    exact tendsto_nhds_unique hleft (hright.congr (fun N => (heq N).symm))
 80239  
 80240  /-- O adjunto inteiro satisfaz os testes locais e, portanto, pertence ao gráfico de JS. -/
 80241  theorem modulator_adjoint_le :
 80242      LinearPMap.adjoint (closedModulatorCandidate P) ≤ closedModulatorCandidate P := by
 80243    apply LinearPMap.le_of_le_graph
 80244    intro p hp
 80245    rcases p with ⟨p, q⟩
 80246    rw [LinearPMap.mem_graph_iff] at hp
 80247    obtain ⟨x, hx, hy⟩ := hp
 80248    dsimp only at hx hy
 80249    rw [← hx, ← hy]
 80250    apply weak_pair_mem_graph
 80251    intro N b
 80252    exact ((LinearPMap.adjoint_isFormalAdjoint
 80253      (modulatorCandidate_domain_dense (P := P))).symm
 80254        (⟨b, levelSpace_mem_domain b.property⟩ : (closedModulatorCandidate P).domain) x).symm
 80255  
 80256  /-- JS da torre é auto-adjunto, sem hipótese de auto-adjunticidade ou base importada. -/
 80257  theorem modulatorCandidate_selfadjoint : IsSelfAdjoint (closedModulatorCandidate P) := by
 80258    rw [LinearPMap.isSelfAdjoint_def]
 80259    exact le_antisymm modulator_adjoint_le
 80260      (modulator_is_symmetric.le_adjoint modulatorCandidate_domain_dense)
 80261  
 80262  #print axioms weak_pair_mem_graph
 80263  #print axioms modulator_is_symmetric
 80264  #print axioms modulatorCandidate_selfadjoint
 80265  end
 80266  end ChatgptAudit
 80267  ''',
 80268      "TGLExt/ModulatorPositive.lean":
 80269  r'''-- ---------------------------------------------------------------------
 80270  -- PEDRA DA BANCADA CHATGPT (05/09/2026) — transposta em 05/09/2026
 80271  -- Procedencia: C:\IALD\Central de Patentes\Chatgpt (bancada da outra sessao,
 80272  --   sob direcao do operador; TUNEL\TUNEL_PROTOCOLO.md).
 80273  -- Auditoria da gerencia (sessao Claude d554e796, 05/09/2026): recompilacao
 80274  --   independente 20/20 exit 0; sonda #print axioms dos teoremas de manchete =
 80275  --   [propext, Classical.choice, Quot.sound]; zero sorry; enunciados conferidos.
 80276  -- Transposicao MECANICA: apenas (a) este cabecalho, (b) "import TGLExt" (root)
 80277  --   expandido no bloco de imports da epoca, (c) imports internos da bancada
 80278  --   prefixados com TGLExt. — nada mais foi alterado. Namespace ChatgptAudit
 80279  --   PRESERVADO como marca de procedencia.
 80280  -- Estatuto: [REAL — Lean] analise modular da torre produto (S, J·S, Delta,
 80281  --   Delta^{it}, invariancia do bicomutante). NAO move gate; NAO e fisica;
 80282  --   NOT_FALSIFIED nunca e CONFIRMED.
 80283  -- ---------------------------------------------------------------------
 80284  import TGLExt.ModulatorSelfAdjoint
 80285  
 80286  set_option autoImplicit false
 80287  set_option maxHeartbeats 2000000
 80288  
 80289  namespace ChatgptAudit
 80290  open TGLExt Matrix Filter Topology
 80291  open scoped ComplexConjugate
 80292  noncomputable section
 80293  variable {P : SiteProfile}
 80294  
 80295  theorem half_level_entry (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ)
 80296      (i j : chainIdx N) :
 80297      towerDeltaHalfLevel P N a i j =
 80298        ((Real.sqrt (towerW P N i) / Real.sqrt (towerW P N j) : ℝ) : ℂ) * a i j := by
 80299    unfold towerDeltaHalfLevel profileRoot profileRootInv
 80300    simp only [diagonal_mul, mul_diagonal]
 80301    push_cast
 80302    ring
 80303  
 80304  theorem half_level_quadratic (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 80305      tInner P N a (towerDeltaHalfLevel P N a) =
 80306        ((∑ k, towerW P N k * ∑ j,
 80307          (Real.sqrt (towerW P N j) / Real.sqrt (towerW P N k)) *
 80308            Complex.normSq (a j k) : ℝ) : ℂ) := by
 80309    rw [tInner_apply]
 80310    push_cast
 80311    apply Finset.sum_congr rfl
 80312    intro k _
 80313    congr 1
 80314    apply Finset.sum_congr rfl
 80315    intro j _
 80316    rw [half_level_entry]
 80317    push_cast
 80318    rw [Complex.normSq_eq_conj_mul_self]
 80319    ring
 80320  
 80321  theorem half_level_positive (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 80322      0 ≤ (tInner P N a (towerDeltaHalfLevel P N a)).re := by
 80323    rw [half_level_quadratic, Complex.ofReal_re]
 80324    apply Finset.sum_nonneg
 80325    intro k _
 80326    apply mul_nonneg (le_of_lt (towerW_pos P N k))
 80327    apply Finset.sum_nonneg
 80328    intro j _
 80329    exact mul_nonneg (div_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
 80330      (Complex.normSq_nonneg _)
 80331  
 80332  theorem modulator_local_positive (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 80333      0 ≤ (inner ℂ ((tof P N a : TowerPre P) : TowerHilbert P)
 80334        (closedModulatorCandidate P ⟨((tof P N a : TowerPre P) : TowerHilbert P),
 80335          local_vector_mem_domain a⟩)).re := by
 80336    rw [modulatorCandidate_local, UniformSpace.Completion.inner_coe,
 80337      towerPre_inner_def, innerPre_tof_same]
 80338    exact half_level_positive N a
 80339  
 80340  theorem modulator_level_positive {N : ℕ} (x : closedTomitaDomain P)
 80341      (hx : (x : TowerHilbert P) ∈ levelSpace P N) :
 80342      0 ≤ (inner ℂ (x : TowerHilbert P) (closedModulatorCandidate P x)).re := by
 80343    obtain ⟨a, ha⟩ := hx
 80344    have heq : x = ⟨((tof P N a : TowerPre P) : TowerHilbert P),
 80345        local_vector_mem_domain a⟩ := Subtype.ext ha.symm
 80346    rw [heq]
 80347    exact modulator_local_positive N a
 80348  
 80349  /-- Positividade no domínio completo, passada pelo limite em norma de gráfico. -/
 80350  theorem modulatorCandidate_positive (x : closedTomitaDomain P) :
 80351      0 ≤ (inner ℂ (x : TowerHilbert P) (closedModulatorCandidate P x)).re := by
 80352    have hi := (levelProject_tendsto (x : TowerHilbert P)).inner
 80353      (𝕜 := ℂ) (levelProject_tendsto (closedModulatorCandidate P x))
 80354    apply ge_of_tendsto (Complex.continuous_re.tendsto _ |>.comp hi)
 80355    filter_upwards with N
 80356    dsimp only [Function.comp_apply]
 80357    rw [← modulator_projection_commutes x N]
 80358    exact modulator_level_positive
 80359      ⟨levelProject P N (x : TowerHilbert P),
 80360        levelSpace_mem_domain (levelProject_mem N (x : TowerHilbert P))⟩
 80361      (levelProject_mem N (x : TowerHilbert P))
 80362  
 80363  theorem JS_positive_selfadjoint (P : SiteProfile) :
 80364      IsSelfAdjoint (closedModulatorCandidate P) ∧
 80365        ∀ x : closedTomitaDomain P,
 80366          0 ≤ (inner ℂ (x : TowerHilbert P) (closedModulatorCandidate P x)).re :=
 80367    ⟨modulatorCandidate_selfadjoint, modulatorCandidate_positive⟩
 80368  
 80369  #print axioms half_level_positive
 80370  #print axioms modulatorCandidate_positive
 80371  #print axioms JS_positive_selfadjoint
 80372  end
 80373  end ChatgptAudit
 80374  ''',
 80375      "TGLExt/ModulatorPolar.lean":
 80376  r'''-- ---------------------------------------------------------------------
 80377  -- PEDRA DA BANCADA CHATGPT (05/09/2026) — transposta em 05/09/2026
 80378  -- Procedencia: C:\IALD\Central de Patentes\Chatgpt (bancada da outra sessao,
 80379  --   sob direcao do operador; TUNEL\TUNEL_PROTOCOLO.md).
 80380  -- Auditoria da gerencia (sessao Claude d554e796, 05/09/2026): recompilacao
 80381  --   independente 20/20 exit 0; sonda #print axioms dos teoremas de manchete =
 80382  --   [propext, Classical.choice, Quot.sound]; zero sorry; enunciados conferidos.
 80383  -- Transposicao MECANICA: apenas (a) este cabecalho, (b) "import TGLExt" (root)
 80384  --   expandido no bloco de imports da epoca, (c) imports internos da bancada
 80385  --   prefixados com TGLExt. — nada mais foi alterado. Namespace ChatgptAudit
 80386  --   PRESERVADO como marca de procedencia.
 80387  -- Estatuto: [REAL — Lean] analise modular da torre produto (S, J·S, Delta,
 80388  --   Delta^{it}, invariancia do bicomutante). NAO move gate; NAO e fisica;
 80389  --   NOT_FALSIFIED nunca e CONFIRMED.
 80390  -- ---------------------------------------------------------------------
 80391  import TGLExt.ModulatorPositive
 80392  
 80393  set_option autoImplicit false
 80394  set_option maxHeartbeats 2000000
 80395  
 80396  namespace ChatgptAudit
 80397  open TGLExt
 80398  noncomputable section
 80399  variable {P : SiteProfile}
 80400  
 80401  theorem closedTomita_injective : Function.Injective (closedTomita P) := by
 80402    intro x y h
 80403    have heq : (⟨closedTomita P x, closedTomita_maps_domain x⟩ : closedTomitaDomain P) =
 80404        ⟨closedTomita P y, closedTomita_maps_domain y⟩ := Subtype.ext h
 80405    have hi := congrArg (closedTomita P) heq
 80406    rw [closedTomita_involutive, closedTomita_involutive] at hi
 80407    exact Subtype.ext hi
 80408  
 80409  theorem modulatorCandidate_injective :
 80410      Function.Injective (fun x : closedTomitaDomain P => closedModulatorCandidate P x) := by
 80411    intro x y h
 80412    apply closedTomita_injective
 80413    have hi := congrArg (towerJ P) h
 80414    simpa only [candidate_factorization] using hi
 80415  
 80416  theorem modulatorCandidate_denseRange :
 80417      DenseRange (fun x : closedTomitaDomain P => closedModulatorCandidate P x) := by
 80418    apply Dense.mono ?_ (towerPre_denseRange (P := P))
 80419    rintro _ ⟨v, rfl⟩
 80420    obtain ⟨N, a, rfl⟩ := exists_tof v
 80421    let z : closedTomitaDomain P :=
 80422      ⟨((tof P N (profileJlevel P N a) : TowerPre P) : TowerHilbert P),
 80423        local_vector_mem_domain (profileJlevel P N a)⟩
 80424    refine ⟨⟨closedTomita P z, closedTomita_maps_domain z⟩, ?_⟩
 80425    change towerJ P (closedTomita P ⟨closedTomita P z, closedTomita_maps_domain z⟩) = _
 80426    rw [closedTomita_involutive]
 80427    change towerJ P ((tof P N (profileJlevel P N a) : TowerPre P) : TowerHilbert P) = _
 80428    rw [← profileJpre_tof, ← towerJ_coe, towerJ_involutive]
 80429  
 80430  /-- A parte positiva fechada da fatoração polar, agora com positividade e adjunto provados.
 80431      A construção tipada do quadrado Δ e do cálculo espectral é uma obrigação separada. -/
 80432  abbrev towerDeltaHalfClosed (P : SiteProfile) := closedModulatorCandidate P
 80433  
 80434  theorem tower_polar_decomposition (P : SiteProfile) :
 80435      IsSelfAdjoint (towerDeltaHalfClosed P) ∧
 80436      (∀ x : closedTomitaDomain P,
 80437        0 ≤ (inner ℂ (x : TowerHilbert P) (towerDeltaHalfClosed P x)).re) ∧
 80438      Function.Injective (fun x : closedTomitaDomain P => towerDeltaHalfClosed P x) ∧
 80439      DenseRange (fun x : closedTomitaDomain P => towerDeltaHalfClosed P x) ∧
 80440      (∀ x : closedTomitaDomain P,
 80441        closedTomita P x = towerJ P (towerDeltaHalfClosed P x)) :=
 80442    ⟨modulatorCandidate_selfadjoint, modulatorCandidate_positive,
 80443      modulatorCandidate_injective, modulatorCandidate_denseRange,
 80444      fun x => (candidate_factorization x).symm⟩
 80445  
 80446  #print axioms modulatorCandidate_injective
 80447  #print axioms modulatorCandidate_denseRange
 80448  #print axioms tower_polar_decomposition
 80449  end
 80450  end ChatgptAudit
 80451  ''',
 80452      "TGLExt/ModularSquare.lean":
 80453  r'''-- ---------------------------------------------------------------------
 80454  -- PEDRA DA BANCADA CHATGPT (05/09/2026) — transposta em 05/09/2026
 80455  -- Procedencia: C:\IALD\Central de Patentes\Chatgpt (bancada da outra sessao,
 80456  --   sob direcao do operador; TUNEL\TUNEL_PROTOCOLO.md).
 80457  -- Auditoria da gerencia (sessao Claude d554e796, 05/09/2026): recompilacao
 80458  --   independente 20/20 exit 0; sonda #print axioms dos teoremas de manchete =
 80459  --   [propext, Classical.choice, Quot.sound]; zero sorry; enunciados conferidos.
 80460  -- Transposicao MECANICA: apenas (a) este cabecalho, (b) "import TGLExt" (root)
 80461  --   expandido no bloco de imports da epoca, (c) imports internos da bancada
 80462  --   prefixados com TGLExt. — nada mais foi alterado. Namespace ChatgptAudit
 80463  --   PRESERVADO como marca de procedencia.
 80464  -- Estatuto: [REAL — Lean] analise modular da torre produto (S, J·S, Delta,
 80465  --   Delta^{it}, invariancia do bicomutante). NAO move gate; NAO e fisica;
 80466  --   NOT_FALSIFIED nunca e CONFIRMED.
 80467  -- ---------------------------------------------------------------------
 80468  import TGLExt.ModulatorPolar
 80469  
 80470  set_option autoImplicit false
 80471  set_option maxHeartbeats 2000000
 80472  
 80473  namespace ChatgptAudit
 80474  open TGLExt Filter Topology
 80475  noncomputable section
 80476  variable {P : SiteProfile}
 80477  
 80478  /-- Domínio do quadrado: x pertence ao domínio de A e Ax também. -/
 80479  def modularSquareDomain (P : SiteProfile) : Submodule ℂ (TowerHilbert P) :=
 80480    ((closedModulatorCandidate P).domain.comap (closedModulatorCandidate P).toFun).map
 80481      (closedModulatorCandidate P).domain.subtype
 80482  
 80483  theorem squareDomain_le : modularSquareDomain P ≤ (closedModulatorCandidate P).domain := by
 80484    rintro x ⟨z, hz, rfl⟩
 80485    exact z.property
 80486  
 80487  def squareInput (P : SiteProfile) : modularSquareDomain P →ₗ[ℂ] (closedModulatorCandidate P).domain :=
 80488    Submodule.inclusion squareDomain_le
 80489  
 80490  theorem squareInput_image_mem (x : modularSquareDomain P) :
 80491      closedModulatorCandidate P (squareInput P x) ∈ (closedModulatorCandidate P).domain := by
 80492    obtain ⟨z, hz, heq⟩ := x.property
 80493    have h : z = squareInput P x := Subtype.ext heq
 80494    exact h ▸ hz
 80495  
 80496  def squareMid (P : SiteProfile) : modularSquareDomain P →ₗ[ℂ] (closedModulatorCandidate P).domain :=
 80497    ((closedModulatorCandidate P).toFun.comp (squareInput P)).codRestrict
 80498      (closedModulatorCandidate P).domain squareInput_image_mem
 80499  
 80500  def towerDeltaClosed (P : SiteProfile) : TowerHilbert P →ₗ.[ℂ] TowerHilbert P where
 80501    domain := modularSquareDomain P
 80502    toFun := (closedModulatorCandidate P).toFun.comp (squareMid P)
 80503  
 80504  theorem squareInput_coe (x : modularSquareDomain P) :
 80505      (squareInput P x : TowerHilbert P) = (x : TowerHilbert P) := rfl
 80506  
 80507  theorem squareMid_coe (x : modularSquareDomain P) :
 80508      (squareMid P x : TowerHilbert P) = closedModulatorCandidate P (squareInput P x) := rfl
 80509  
 80510  theorem delta_apply (x : modularSquareDomain P) :
 80511      towerDeltaClosed P x = closedModulatorCandidate P (squareMid P x) := rfl
 80512  
 80513  theorem squareDomain_iff (x : TowerHilbert P) :
 80514      x ∈ modularSquareDomain P ↔
 80515        ∃ hx : x ∈ (closedModulatorCandidate P).domain,
 80516          closedModulatorCandidate P ⟨x, hx⟩ ∈ (closedModulatorCandidate P).domain := by
 80517    constructor
 80518    · intro hx
 80519      exact ⟨squareDomain_le hx, squareInput_image_mem ⟨x, hx⟩⟩
 80520    · rintro ⟨hx, hax⟩
 80521      exact ⟨⟨x, hx⟩, hax, rfl⟩
 80522  
 80523  theorem delta_is_symmetric : (towerDeltaClosed P).IsFormalAdjoint (towerDeltaClosed P) := by
 80524    intro x y
 80525    calc
 80526      _ = inner ℂ (squareMid P x : TowerHilbert P)
 80527          (closedModulatorCandidate P (squareInput P y)) :=
 80528        modulator_is_symmetric (squareMid P x) (squareInput P y)
 80529      _ = inner ℂ (squareInput P x : TowerHilbert P)
 80530          (closedModulatorCandidate P (squareMid P y)) :=
 80531        modulator_is_symmetric (squareInput P x) (squareMid P y)
 80532      _ = _ := rfl
 80533  
 80534  theorem delta_quadratic (x : modularSquareDomain P) :
 80535      inner ℂ (x : TowerHilbert P) (towerDeltaClosed P x) =
 80536        inner ℂ (closedModulatorCandidate P (squareInput P x))
 80537          (closedModulatorCandidate P (squareInput P x)) :=
 80538    (modulator_is_symmetric (squareInput P x) (squareMid P x)).symm
 80539  
 80540  theorem delta_positive (x : modularSquareDomain P) :
 80541      0 ≤ (inner ℂ (x : TowerHilbert P) (towerDeltaClosed P x)).re := by
 80542    rw [delta_quadratic]
 80543    exact inner_self_nonneg (𝕜 := ℂ) (x := closedModulatorCandidate P (squareInput P x))
 80544  
 80545  theorem levelSpace_mem_squareDomain {N : ℕ} {x : TowerHilbert P}
 80546      (hx : x ∈ levelSpace P N) : x ∈ modularSquareDomain P := by
 80547    rw [squareDomain_iff]
 80548    refine ⟨levelSpace_mem_domain hx, ?_⟩
 80549    exact levelSpace_mem_domain (modulator_preserves_level ⟨x, levelSpace_mem_domain hx⟩ hx)
 80550  
 80551  theorem squareDomain_dense : Dense (modularSquareDomain P : Set (TowerHilbert P)) := by
 80552    apply Dense.mono ?_ (towerPre_denseRange (P := P))
 80553    rintro _ ⟨v, rfl⟩
 80554    obtain ⟨N, a, rfl⟩ := exists_tof v
 80555    exact levelSpace_mem_squareDomain (N := N) ⟨a, rfl⟩
 80556  
 80557  theorem square_local (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 80558      towerDeltaClosed P ⟨((tof P N a : TowerPre P) : TowerHilbert P),
 80559        levelSpace_mem_squareDomain (N := N) ⟨a, rfl⟩⟩ =
 80560          ((tof P N (towerDeltaLevel P N a) : TowerPre P) : TowerHilbert P) := by
 80561    let x : modularSquareDomain P := ⟨((tof P N a : TowerPre P) : TowerHilbert P),
 80562      levelSpace_mem_squareDomain (N := N) ⟨a, rfl⟩⟩
 80563    have hm : squareMid P x =
 80564        ⟨((tof P N (towerDeltaHalfLevel P N a) : TowerPre P) : TowerHilbert P),
 80565          local_vector_mem_domain _⟩ := by
 80566      apply Subtype.ext
 80567      exact modulatorCandidate_local a
 80568    change closedModulatorCandidate P (squareMid P x) = _
 80569    rw [hm, modulatorCandidate_local, delta_is_the_square_of_its_half]
 80570  
 80571  #print axioms squareDomain_iff
 80572  #print axioms delta_positive
 80573  #print axioms squareDomain_dense
 80574  #print axioms square_local
 80575  end
 80576  end ChatgptAudit
 80577  ''',
 80578      "TGLExt/ModularSquareAdjoint.lean":
 80579  r'''-- ---------------------------------------------------------------------
 80580  -- PEDRA DA BANCADA CHATGPT (05/09/2026) — transposta em 05/09/2026
 80581  -- Procedencia: C:\IALD\Central de Patentes\Chatgpt (bancada da outra sessao,
 80582  --   sob direcao do operador; TUNEL\TUNEL_PROTOCOLO.md).
 80583  -- Auditoria da gerencia (sessao Claude d554e796, 05/09/2026): recompilacao
 80584  --   independente 20/20 exit 0; sonda #print axioms dos teoremas de manchete =
 80585  --   [propext, Classical.choice, Quot.sound]; zero sorry; enunciados conferidos.
 80586  -- Transposicao MECANICA: apenas (a) este cabecalho, (b) "import TGLExt" (root)
 80587  --   expandido no bloco de imports da epoca, (c) imports internos da bancada
 80588  --   prefixados com TGLExt. — nada mais foi alterado. Namespace ChatgptAudit
 80589  --   PRESERVADO como marca de procedencia.
 80590  -- Estatuto: [REAL — Lean] analise modular da torre produto (S, J·S, Delta,
 80591  --   Delta^{it}, invariancia do bicomutante). NAO move gate; NAO e fisica;
 80592  --   NOT_FALSIFIED nunca e CONFIRMED.
 80593  -- ---------------------------------------------------------------------
 80594  import TGLExt.ModularSquare
 80595  
 80596  set_option autoImplicit false
 80597  set_option maxHeartbeats 400000
 80598  
 80599  namespace ChatgptAudit
 80600  open TGLExt Filter Topology
 80601  noncomputable section
 80602  variable {P : SiteProfile}
 80603  
 80604  theorem delta_preserves_level {N : ℕ} (x : modularSquareDomain P)
 80605      (hx : (x : TowerHilbert P) ∈ levelSpace P N) :
 80606      towerDeltaClosed P x ∈ levelSpace P N :=
 80607    modulator_preserves_level (squareMid P x)
 80608      (modulator_preserves_level (squareInput P x) hx)
 80609  
 80610  def WeakDeltaPair (P : SiteProfile) (x y : TowerHilbert P) : Prop :=
 80611    ∀ (N : ℕ) (b : levelSpace P N), inner ℂ (b : TowerHilbert P) y =
 80612      inner ℂ (towerDeltaClosed P ⟨b, levelSpace_mem_squareDomain b.property⟩) x
 80613  
 80614  theorem delta_weak_pair (x : modularSquareDomain P) :
 80615      WeakDeltaPair P x (towerDeltaClosed P x) :=
 80616    fun _ b => (delta_is_symmetric (P := P) ⟨b, levelSpace_mem_squareDomain b.property⟩ x).symm
 80617  
 80618  theorem weak_delta_projects {x y : TowerHilbert P} (h : WeakDeltaPair P x y) (N : ℕ) :
 80619      towerDeltaClosed P ⟨levelProject P N x,
 80620        levelSpace_mem_squareDomain (levelProject_mem N x)⟩ = levelProject P N y := by
 80621    let z : modularSquareDomain P :=
 80622      ⟨levelProject P N x, levelSpace_mem_squareDomain (levelProject_mem N x)⟩
 80623    have hz : towerDeltaClosed P z ∈ levelSpace P N :=
 80624      delta_preserves_level z (levelProject_mem N x)
 80625    let b : levelSpace P N := ⟨towerDeltaClosed P z - levelProject P N y,
 80626      (levelSpace P N).sub_mem hz (levelProject_mem N y)⟩
 80627    have hbD := delta_preserves_level
 80628      (⟨b, levelSpace_mem_squareDomain b.property⟩ : modularSquareDomain P) b.property
 80629    have hi : inner ℂ (b : TowerHilbert P) (towerDeltaClosed P z) =
 80630        inner ℂ (b : TowerHilbert P) (levelProject P N y) := by
 80631      calc
 80632        _ = inner ℂ (towerDeltaClosed P ⟨b, levelSpace_mem_squareDomain b.property⟩)
 80633            (levelProject P N x) :=
 80634          (delta_is_symmetric (P := P) ⟨b, levelSpace_mem_squareDomain b.property⟩ z).symm
 80635        _ = inner ℂ (towerDeltaClosed P ⟨b, levelSpace_mem_squareDomain b.property⟩) x :=
 80636          levelProject_inner (P := P) (N := N) hbD x
 80637        _ = inner ℂ (b : TowerHilbert P) y := (h N b).symm
 80638        _ = _ := (levelProject_inner (P := P) (N := N) b.property y).symm
 80639    apply sub_eq_zero.mp
 80640    apply (inner_self_eq_zero (𝕜 := ℂ)).mp
 80641    change inner ℂ (b : TowerHilbert P) (towerDeltaClosed P z - levelProject P N y) = 0
 80642    rw [inner_sub_right, hi, sub_self]
 80643  
 80644  /-- A estimativa de energia controla a primeira potência antes de afirmar domínio. -/
 80645  theorem weak_delta_energy_bound {x y : TowerHilbert P} (h : WeakDeltaPair P x y) (N : ℕ) :
 80646      ‖closedModulatorCandidate P ⟨levelProject P N x,
 80647        levelSpace_mem_domain (levelProject_mem N x)⟩‖ ≤ ‖x‖ + ‖y‖ + 1 := by
 80648    let z : modularSquareDomain P :=
 80649      ⟨levelProject P N x, levelSpace_mem_squareDomain (levelProject_mem N x)⟩
 80650    have hi : ‖closedModulatorCandidate P (squareInput P z)‖ ^ 2 =
 80651        (inner ℂ (levelProject P N x) (levelProject P N y)).re := by
 80652      rw [norm_sq_eq_re_inner (𝕜 := ℂ), ← delta_quadratic]
 80653      rw [show towerDeltaClosed P z = levelProject P N y from weak_delta_projects h N]
 80654      rfl
 80655    have hbound : (inner ℂ (levelProject P N x) (levelProject P N y)).re ≤ ‖x‖ * ‖y‖ :=
 80656      (re_inner_le_norm (𝕜 := ℂ) _ _).trans
 80657        (mul_le_mul ((levelSpace P N).norm_starProjection_apply_le x)
 80658          ((levelSpace P N).norm_starProjection_apply_le y) (norm_nonneg _) (norm_nonneg _))
 80659    have hn := norm_nonneg (closedModulatorCandidate P (squareInput P z))
 80660    change ‖closedModulatorCandidate P (squareInput P z)‖ ≤ ‖x‖ + ‖y‖ + 1
 80661    nlinarith [norm_nonneg x, norm_nonneg y, sq_nonneg (‖x‖ - ‖y‖)]
 80662  
 80663  theorem weak_delta_functional_bound {x y : TowerHilbert P} (h : WeakDeltaPair P x y)
 80664      (b : (closedModulatorCandidate P).domain) :
 80665      ‖inner ℂ x (closedModulatorCandidate P b)‖ ≤ (‖x‖ + ‖y‖ + 1) * ‖(b : TowerHilbert P)‖ := by
 80666    have ht := ((levelProject_tendsto x).inner (𝕜 := ℂ)
 80667      (tendsto_const_nhds (x := closedModulatorCandidate P b))).norm
 80668    apply le_of_tendsto ht
 80669    filter_upwards with N
 80670    rw [← modulator_is_symmetric
 80671      (⟨levelProject P N x, levelSpace_mem_domain (levelProject_mem N x)⟩ :
 80672        (closedModulatorCandidate P).domain) b]
 80673    exact (norm_inner_le_norm (𝕜 := ℂ) _ _).trans
 80674      (mul_le_mul_of_nonneg_right (weak_delta_energy_bound h N) (norm_nonneg _))
 80675  
 80676  theorem weak_delta_first_domain {x y : TowerHilbert P} (h : WeakDeltaPair P x y) :
 80677      x ∈ (closedModulatorCandidate P).domain := by
 80678    have hx : x ∈ (LinearPMap.adjoint (closedModulatorCandidate P)).domain := by
 80679      rw [LinearPMap.mem_adjoint_domain_iff]
 80680      exact AddMonoidHomClass.continuous_of_bound
 80681        ((innerₛₗ ℂ x).comp (closedModulatorCandidate P).toFun) (‖x‖ + ‖y‖ + 1)
 80682        (weak_delta_functional_bound h)
 80683    rwa [LinearPMap.isSelfAdjoint_def.mp (modulatorCandidate_selfadjoint (P := P))] at hx
 80684  
 80685  /-- A segunda condição de domínio segue da caracterização fraca já provada de A. -/
 80686  theorem weak_delta_second_graph {x y : TowerHilbert P} (h : WeakDeltaPair P x y) :
 80687      (closedModulatorCandidate P ⟨x, weak_delta_first_domain h⟩, y) ∈
 80688        (closedModulatorCandidate P).graph := by
 80689    apply weak_pair_mem_graph
 80690    intro N b
 80691    let bs : modularSquareDomain P := ⟨b, levelSpace_mem_squareDomain b.property⟩
 80692    calc
 80693      _ = inner ℂ (towerDeltaClosed P bs) x := h N b
 80694      _ = inner ℂ (closedModulatorCandidate P (squareInput P bs))
 80695          (closedModulatorCandidate P ⟨x, weak_delta_first_domain h⟩) :=
 80696        modulator_is_symmetric (squareMid P bs) ⟨x, weak_delta_first_domain h⟩
 80697      _ = _ := rfl
 80698  
 80699  theorem weak_delta_mem_graph {x y : TowerHilbert P} (h : WeakDeltaPair P x y) :
 80700      (x, y) ∈ (towerDeltaClosed P).graph := by
 80701    have hg := weak_delta_second_graph h
 80702    rw [LinearPMap.mem_graph_iff] at hg
 80703    obtain ⟨z, hz, hy⟩ := hg
 80704    dsimp only at hz hy
 80705    have hx2 : x ∈ modularSquareDomain P :=
 80706      (squareDomain_iff x).mpr ⟨weak_delta_first_domain h, hz ▸ z.property⟩
 80707    rw [LinearPMap.mem_graph_iff]
 80708    refine ⟨⟨x, hx2⟩, rfl, ?_⟩
 80709    have hm : squareMid P ⟨x, hx2⟩ = z := Subtype.ext hz.symm
 80710    change closedModulatorCandidate P (squareMid P ⟨x, hx2⟩) = y
 80711    rw [hm]
 80712    exact hy
 80713  
 80714  theorem delta_adjoint_le : LinearPMap.adjoint (towerDeltaClosed P) ≤ towerDeltaClosed P := by
 80715    apply LinearPMap.le_of_le_graph
 80716    rintro ⟨p,q⟩ hp
 80717    rw [LinearPMap.mem_graph_iff] at hp
 80718    obtain ⟨x, hx, hy⟩ := hp
 80719    dsimp only at hx hy
 80720    rw [← hx, ← hy]
 80721    apply weak_delta_mem_graph
 80722    intro N b
 80723    exact ((LinearPMap.adjoint_isFormalAdjoint (squareDomain_dense (P := P))).symm
 80724      (⟨b, levelSpace_mem_squareDomain b.property⟩ : (towerDeltaClosed P).domain) x).symm
 80725  
 80726  theorem delta_selfadjoint : IsSelfAdjoint (towerDeltaClosed P) := by
 80727    rw [LinearPMap.isSelfAdjoint_def]
 80728    exact le_antisymm delta_adjoint_le (delta_is_symmetric.le_adjoint squareDomain_dense)
 80729  
 80730  theorem delta_closed : (towerDeltaClosed P).IsClosed := delta_selfadjoint.isClosed
 80731  
 80732  #print axioms weak_delta_energy_bound
 80733  #print axioms weak_delta_first_domain
 80734  #print axioms delta_selfadjoint
 80735  #print axioms delta_closed
 80736  end
 80737  end ChatgptAudit
 80738  ''',
 80739      "TGLExt/TomitaAdjoint.lean":
 80740  r'''-- ---------------------------------------------------------------------
 80741  -- PEDRA DA BANCADA CHATGPT (05/09/2026) — transposta em 05/09/2026
 80742  -- Procedencia: C:\IALD\Central de Patentes\Chatgpt (bancada da outra sessao,
 80743  --   sob direcao do operador; TUNEL\TUNEL_PROTOCOLO.md).
 80744  -- Auditoria da gerencia (sessao Claude d554e796, 05/09/2026): recompilacao
 80745  --   independente 20/20 exit 0; sonda #print axioms dos teoremas de manchete =
 80746  --   [propext, Classical.choice, Quot.sound]; zero sorry; enunciados conferidos.
 80747  -- Transposicao MECANICA: apenas (a) este cabecalho, (b) "import TGLExt" (root)
 80748  --   expandido no bloco de imports da epoca, (c) imports internos da bancada
 80749  --   prefixados com TGLExt. — nada mais foi alterado. Namespace ChatgptAudit
 80750  --   PRESERVADO como marca de procedencia.
 80751  -- Estatuto: [REAL — Lean] analise modular da torre produto (S, J·S, Delta,
 80752  --   Delta^{it}, invariancia do bicomutante). NAO move gate; NAO e fisica;
 80753  --   NOT_FALSIFIED nunca e CONFIRMED.
 80754  -- ---------------------------------------------------------------------
 80755  import TGLExt.ModularSquareAdjoint
 80756  
 80757  set_option autoImplicit false
 80758  set_option maxHeartbeats 3000000
 80759  
 80760  namespace ChatgptAudit
 80761  open TGLExt
 80762  noncomputable section
 80763  variable {P : SiteProfile}
 80764  
 80765  /-- Domínio do adjunto antilinear: Jy pertence ao domínio da parte positiva. -/
 80766  def tomitaAdjointDomain (P : SiteProfile) : Submodule ℂ (TowerHilbert P) :=
 80767    (closedModulatorCandidate P).domain.comap (towerJequiv P).toLinearEquiv.toLinearMap
 80768  
 80769  def adjointJInput (P : SiteProfile) :
 80770      tomitaAdjointDomain P →ₛₗ[starRingEnd ℂ] (closedModulatorCandidate P).domain :=
 80771    ((towerJequiv P).toLinearEquiv.toLinearMap.domRestrict (tomitaAdjointDomain P)).codRestrict
 80772      (closedModulatorCandidate P).domain (fun y => y.property)
 80773  
 80774  def closedTomitaAdjoint (P : SiteProfile) :
 80775      TowerHilbert P →ₛₗ.[starRingEnd ℂ] TowerHilbert P where
 80776    domain := tomitaAdjointDomain P
 80777    toFun := (closedModulatorCandidate P).toFun.comp (adjointJInput P)
 80778  
 80779  theorem adjointJInput_coe (y : tomitaAdjointDomain P) :
 80780      (adjointJInput P y : TowerHilbert P) = towerJ P (y : TowerHilbert P) := rfl
 80781  
 80782  theorem tomita_pairing_with_J (x : closedTomitaDomain P) (y : TowerHilbert P) :
 80783      inner ℂ (closedTomita P x) y =
 80784        inner ℂ (towerJ P y) (closedModulatorCandidate P x) := by
 80785    rw [← candidate_factorization x]
 80786    have h := towerJ_inner_flip (towerJ P (closedModulatorCandidate P x)) (towerJ P y)
 80787    simpa only [towerJ_involutive] using h
 80788  
 80789  /-- Convenção do adjunto antilinear: <Sx,y> = <S†y,x>. -/
 80790  theorem tomita_adjoint_pairing (x : closedTomitaDomain P) (y : tomitaAdjointDomain P) :
 80791      inner ℂ (closedTomita P x) (y : TowerHilbert P) =
 80792        inner ℂ (closedTomitaAdjoint P y) (x : TowerHilbert P) := by
 80793    rw [tomita_pairing_with_J]
 80794    exact (modulator_is_symmetric (adjointJInput P y) x).symm
 80795  
 80796  /-- Maximalidade: todo par que satisfaz a identidade do adjunto entra no domínio definido. -/
 80797  theorem tomita_adjoint_maximal {y z : TowerHilbert P}
 80798      (h : ∀ x : closedTomitaDomain P,
 80799        inner ℂ (closedTomita P x) y = inner ℂ z (x : TowerHilbert P)) :
 80800      ∃ hy : y ∈ tomitaAdjointDomain P, closedTomitaAdjoint P ⟨y, hy⟩ = z := by
 80801    have hadj : towerJ P y ∈ (LinearPMap.adjoint (closedModulatorCandidate P)).domain := by
 80802      apply LinearPMap.mem_adjoint_domain_of_exists
 80803      refine ⟨z, fun x => ?_⟩
 80804      rw [← h x, tomita_pairing_with_J]
 80805    have hy : y ∈ tomitaAdjointDomain P := by
 80806      change towerJ P y ∈ (closedModulatorCandidate P).domain
 80807      rwa [LinearPMap.isSelfAdjoint_def.mp (modulatorCandidate_selfadjoint (P := P))] at hadj
 80808    refine ⟨hy, ?_⟩
 80809    apply (closedTomita_domain_dense (P := P)).eq_of_inner_left ℂ
 80810    intro x hx
 80811    exact (tomita_adjoint_pairing ⟨x, hx⟩ ⟨y, hy⟩).symm.trans (h ⟨x, hx⟩)
 80812  
 80813  theorem tomita_adjoint_domain_iff (y : TowerHilbert P) :
 80814      y ∈ tomitaAdjointDomain P ↔ ∃ z : TowerHilbert P,
 80815        ∀ x : closedTomitaDomain P,
 80816          inner ℂ (closedTomita P x) y = inner ℂ z (x : TowerHilbert P) := by
 80817    constructor
 80818    · intro hy
 80819      exact ⟨closedTomitaAdjoint P ⟨y, hy⟩, fun x => tomita_adjoint_pairing x ⟨y, hy⟩⟩
 80820    · rintro ⟨z, hz⟩
 80821      exact (tomita_adjoint_maximal hz).choose
 80822  
 80823  theorem tomita_composition_domain (x : closedTomitaDomain P) :
 80824      closedTomita P x ∈ tomitaAdjointDomain P ↔
 80825        closedModulatorCandidate P x ∈ (closedModulatorCandidate P).domain := by
 80826    change towerJ P (closedTomita P x) ∈ (closedModulatorCandidate P).domain ↔ _
 80827    rfl
 80828  
 80829  theorem square_tomita_mem_adjoint (x : modularSquareDomain P) :
 80830      closedTomita P (squareInput P x) ∈ tomitaAdjointDomain P :=
 80831    (tomita_composition_domain (squareInput P x)).mpr (squareInput_image_mem x)
 80832  
 80833  /-- S†S=Δ como valores, no domínio da composição provado acima. -/
 80834  theorem tomita_adjoint_comp_is_delta (x : modularSquareDomain P) :
 80835      closedTomitaAdjoint P ⟨closedTomita P (squareInput P x), square_tomita_mem_adjoint x⟩ =
 80836        towerDeltaClosed P x := rfl
 80837  
 80838  theorem delta_quadratic_is_tomita_norm (x : modularSquareDomain P) :
 80839      (inner ℂ (x : TowerHilbert P) (towerDeltaClosed P x)).re =
 80840        ‖closedTomita P (squareInput P x)‖ ^ 2 := by
 80841    rw [delta_quadratic]
 80842    calc
 80843      _ = ‖closedModulatorCandidate P (squareInput P x)‖ ^ 2 :=
 80844        (norm_sq_eq_re_inner (𝕜 := ℂ) _).symm
 80845      _ = _ := congrArg (fun t : ℝ => t ^ 2)
 80846        (towerJ_norm P (closedTomita P (squareInput P x)))
 80847  
 80848  #print axioms tomita_adjoint_pairing
 80849  #print axioms tomita_adjoint_maximal
 80850  #print axioms tomita_composition_domain
 80851  #print axioms tomita_adjoint_comp_is_delta
 80852  end
 80853  end ChatgptAudit
 80854  ''',
 80855      "TGLExt/ModularInverse.lean":
 80856  r'''-- ---------------------------------------------------------------------
 80857  -- PEDRA DA BANCADA CHATGPT (05/09/2026) — transposta em 05/09/2026
 80858  -- Procedencia: C:\IALD\Central de Patentes\Chatgpt (bancada da outra sessao,
 80859  --   sob direcao do operador; TUNEL\TUNEL_PROTOCOLO.md).
 80860  -- Auditoria da gerencia (sessao Claude d554e796, 05/09/2026): recompilacao
 80861  --   independente 20/20 exit 0; sonda #print axioms dos teoremas de manchete =
 80862  --   [propext, Classical.choice, Quot.sound]; zero sorry; enunciados conferidos.
 80863  -- Transposicao MECANICA: apenas (a) este cabecalho, (b) "import TGLExt" (root)
 80864  --   expandido no bloco de imports da epoca, (c) imports internos da bancada
 80865  --   prefixados com TGLExt. — nada mais foi alterado. Namespace ChatgptAudit
 80866  --   PRESERVADO como marca de procedencia.
 80867  -- Estatuto: [REAL — Lean] analise modular da torre produto (S, J·S, Delta,
 80868  --   Delta^{it}, invariancia do bicomutante). NAO move gate; NAO e fisica;
 80869  --   NOT_FALSIFIED nunca e CONFIRMED.
 80870  -- ---------------------------------------------------------------------
 80871  import TGLExt.TomitaAdjoint
 80872  
 80873  set_option autoImplicit false
 80874  set_option maxHeartbeats 500000
 80875  
 80876  namespace ChatgptAudit
 80877  open TGLExt
 80878  noncomputable section
 80879  variable {P : SiteProfile}
 80880  
 80881  /-- A relação JAJ=A⁻¹ é expressa no gráfico, sem estender o domínio por decreto. -/
 80882  theorem modulator_reciprocal (x : closedTomitaDomain P) :
 80883      ∃ hy : towerJ P (closedModulatorCandidate P x) ∈ closedTomitaDomain P,
 80884        closedModulatorCandidate P ⟨towerJ P (closedModulatorCandidate P x), hy⟩ =
 80885          towerJ P (x : TowerHilbert P) := by
 80886    have hy : towerJ P (closedModulatorCandidate P x) ∈ closedTomitaDomain P := by
 80887      rw [candidate_factorization]
 80888      exact closedTomita_maps_domain x
 80889    refine ⟨hy, ?_⟩
 80890    have hz : (⟨towerJ P (closedModulatorCandidate P x), hy⟩ : closedTomitaDomain P) =
 80891        ⟨closedTomita P x, closedTomita_maps_domain x⟩ := Subtype.ext (candidate_factorization x)
 80892    calc
 80893      _ = closedModulatorCandidate P ⟨closedTomita P x, closedTomita_maps_domain x⟩ :=
 80894        congrArg (fun z : closedTomitaDomain P => closedModulatorCandidate P z) hz
 80895      _ = _ := by
 80896        change towerJ P (closedTomita P ⟨closedTomita P x, closedTomita_maps_domain x⟩) = _
 80897        rw [closedTomita_involutive]
 80898  
 80899  theorem delta_reciprocal (x : modularSquareDomain P) :
 80900      ∃ hy : towerJ P (towerDeltaClosed P x) ∈ modularSquareDomain P,
 80901        towerDeltaClosed P ⟨towerJ P (towerDeltaClosed P x), hy⟩ =
 80902          towerJ P (x : TowerHilbert P) := by
 80903    obtain ⟨h1, e1⟩ := modulator_reciprocal (squareInput P x)
 80904    obtain ⟨h2, e2⟩ := modulator_reciprocal (squareMid P x)
 80905    have hy : towerJ P (towerDeltaClosed P x) ∈ modularSquareDomain P := by
 80906      apply (squareDomain_iff _).mpr
 80907      refine ⟨h2, ?_⟩
 80908      exact e2.symm ▸ h1
 80909    refine ⟨hy, ?_⟩
 80910    have hm : squareMid P ⟨towerJ P (towerDeltaClosed P x), hy⟩ =
 80911        ⟨towerJ P (closedModulatorCandidate P (squareInput P x)), h1⟩ := Subtype.ext e2
 80912    change closedModulatorCandidate P (squareMid P ⟨towerJ P (towerDeltaClosed P x), hy⟩) = _
 80913    rw [hm]
 80914    exact e1
 80915  
 80916  /-- Forma completa de JΔJ=Δ⁻¹, como equivalência de gráficos. -/
 80917  theorem delta_graph_J_swap (x y : TowerHilbert P) :
 80918      (x, y) ∈ (towerDeltaClosed P).graph ↔
 80919        (towerJ P y, towerJ P x) ∈ (towerDeltaClosed P).graph := by
 80920    have forward (a b : TowerHilbert P) (h : (a,b) ∈ (towerDeltaClosed P).graph) :
 80921        (towerJ P b, towerJ P a) ∈ (towerDeltaClosed P).graph := by
 80922      rw [LinearPMap.mem_graph_iff] at h ⊢
 80923      obtain ⟨z, hz, heq⟩ := h
 80924      dsimp only at hz heq
 80925      obtain ⟨hy, ey⟩ := delta_reciprocal z
 80926      rw [← hz, ← heq]
 80927      exact ⟨⟨towerJ P (towerDeltaClosed P z), hy⟩, rfl, ey⟩
 80928    constructor
 80929    · exact forward x y
 80930    · intro h
 80931      simpa only [towerJ_involutive] using forward (towerJ P y) (towerJ P x) h
 80932  
 80933  theorem delta_injective :
 80934      Function.Injective (fun x : modularSquareDomain P => towerDeltaClosed P x) := by
 80935    intro x y h
 80936    have hm : squareMid P x = squareMid P y := modulatorCandidate_injective h
 80937    have hfirst : squareInput P x = squareInput P y :=
 80938      modulatorCandidate_injective (congrArg Subtype.val hm)
 80939    apply Subtype.ext
 80940    exact congrArg (fun z : (closedModulatorCandidate P).domain => (z : TowerHilbert P)) hfirst
 80941  
 80942  theorem delta_positive_selfadjoint (P : SiteProfile) :
 80943      IsSelfAdjoint (towerDeltaClosed P) ∧
 80944        ∀ x : modularSquareDomain P,
 80945          0 ≤ (inner ℂ (x : TowerHilbert P) (towerDeltaClosed P x)).re :=
 80946    ⟨delta_selfadjoint, delta_positive⟩
 80947  
 80948  #print axioms delta_reciprocal
 80949  #print axioms delta_graph_J_swap
 80950  #print axioms delta_injective
 80951  #print axioms delta_positive_selfadjoint
 80952  end
 80953  end ChatgptAudit
 80954  ''',
 80955      "TGLExt/ModularFlowLevel.lean":
 80956  r'''-- ---------------------------------------------------------------------
 80957  -- PEDRA DA BANCADA CHATGPT (05/09/2026) — transposta em 05/09/2026
 80958  -- Procedencia: C:\IALD\Central de Patentes\Chatgpt (bancada da outra sessao,
 80959  --   sob direcao do operador; TUNEL\TUNEL_PROTOCOLO.md).
 80960  -- Auditoria da gerencia (sessao Claude d554e796, 05/09/2026): recompilacao
 80961  --   independente 20/20 exit 0; sonda #print axioms dos teoremas de manchete =
 80962  --   [propext, Classical.choice, Quot.sound]; zero sorry; enunciados conferidos.
 80963  -- Transposicao MECANICA: apenas (a) este cabecalho, (b) "import TGLExt" (root)
 80964  --   expandido no bloco de imports da epoca, (c) imports internos da bancada
 80965  --   prefixados com TGLExt. — nada mais foi alterado. Namespace ChatgptAudit
 80966  --   PRESERVADO como marca de procedencia.
 80967  -- Estatuto: [REAL — Lean] analise modular da torre produto (S, J·S, Delta,
 80968  --   Delta^{it}, invariancia do bicomutante). NAO move gate; NAO e fisica;
 80969  --   NOT_FALSIFIED nunca e CONFIRMED.
 80970  -- ---------------------------------------------------------------------
 80971  import TGLExt.ModularInverse
 80972  import Mathlib.Analysis.Complex.Exponential
 80973  
 80974  set_option autoImplicit false
 80975  set_option maxHeartbeats 600000
 80976  
 80977  namespace ChatgptAudit
 80978  open TGLExt Matrix
 80979  open scoped ComplexConjugate
 80980  noncomputable section
 80981  variable {P : SiteProfile}
 80982  
 80983  def modularPhase (t r : ℝ) : ℂ := Complex.exp ((t * r : ℝ) * Complex.I)
 80984  
 80985  theorem modularPhase_add (s t r : ℝ) :
 80986      modularPhase (s+t) r = modularPhase s r * modularPhase t r := by
 80987    unfold modularPhase
 80988    rw [show (((s+t)*r : ℝ) : ℂ)*Complex.I =
 80989        ((s*r : ℝ) : ℂ)*Complex.I + ((t*r : ℝ) : ℂ)*Complex.I by push_cast; ring,
 80990      Complex.exp_add]
 80991  
 80992  theorem modularPhase_norm (t r : ℝ) : ‖modularPhase t r‖ = 1 := by
 80993    simp [modularPhase, Complex.norm_exp]
 80994  
 80995  def flowLevel (P : SiteProfile) (t : ℝ) (N : ℕ)
 80996      (a : Matrix (chainIdx N) (chainIdx N) ℂ) : Matrix (chainIdx N) (chainIdx N) ℂ :=
 80997    fun i j => modularPhase t (Real.log (towerW P N i) - Real.log (towerW P N j)) * a i j
 80998  
 80999  theorem flowLevel_add (t : ℝ) (N : ℕ) (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 81000      flowLevel P t N (a+b) = flowLevel P t N a + flowLevel P t N b := by
 81001    ext i j
 81002    simp [flowLevel, mul_add]
 81003  
 81004  theorem flowLevel_smul (t : ℝ) (N : ℕ) (c : ℂ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 81005      flowLevel P t N (c • a) = c • flowLevel P t N a := by
 81006    ext i j
 81007    simp only [flowLevel, Matrix.smul_apply, smul_eq_mul]
 81008    ring
 81009  
 81010  theorem flowLevel_zero_time (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 81011      flowLevel P 0 N a = a := by ext i j; simp [flowLevel, modularPhase]
 81012  
 81013  theorem flowLevel_group (s t : ℝ) (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 81014      flowLevel P s N (flowLevel P t N a) = flowLevel P (s+t) N a := by
 81015    ext i j
 81016    simp only [flowLevel, modularPhase_add, mul_assoc]
 81017  
 81018  theorem flowLevel_normSq (t : ℝ) (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ)
 81019      (i j : chainIdx N) : Complex.normSq (flowLevel P t N a i j) = Complex.normSq (a i j) := by
 81020    rw [flowLevel, map_mul, Complex.normSq_eq_norm_sq, modularPhase_norm, one_pow, one_mul]
 81021  
 81022  theorem flowLevel_inner_self (t : ℝ) (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 81023      tInner P N (flowLevel P t N a) (flowLevel P t N a) = tInner P N a a := by
 81024    simp only [tInner_self_eq, flowLevel_normSq]
 81025  
 81026  theorem flowLevel_step (t : ℝ) (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 81027      flowLevel P t (N+1) (towerStep a) = towerStep (flowLevel P t N a) := by
 81028    ext ⟨i,u⟩ ⟨j,v⟩
 81029    by_cases huv : u = v
 81030    · subst v
 81031      have hu : siteW (P.w (N+1)) u ≠ 0 :=
 81032        ne_of_gt (siteW_pos (P.pos _) (P.lt_one _) u)
 81033      simp only [flowLevel, towerW, Real.log_mul (ne_of_gt (towerW_pos P N i)) hu,
 81034        Real.log_mul (ne_of_gt (towerW_pos P N j)) hu]
 81035      simp [towerStep, Matrix.kroneckerMap_apply, flowLevel]
 81036    · simp [flowLevel, towerStep, Matrix.kroneckerMap_apply, Matrix.one_apply_ne huv]
 81037  
 81038  theorem flowLevel_push (P : SiteProfile) (t : ℝ) :
 81039      ∀ {N M : ℕ} (h : N ≤ M) (a : Matrix (chainIdx N) (chainIdx N) ℂ),
 81040        flowLevel P t M (tPush h a) = tPush h (flowLevel P t N a) := by
 81041    intro N M h a
 81042    induction M, h using Nat.le_induction with
 81043    | base => rw [tPush_self, tPush_self]
 81044    | succ M hNM ih => rw [tPush_succ hNM, tPush_succ hNM, flowLevel_step, ih]
 81045  
 81046  theorem flowLevel_continuous (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 81047      Continuous (fun t : ℝ => flowLevel P t N a) := by
 81048    unfold flowLevel modularPhase
 81049    fun_prop
 81050  
 81051  #print axioms flowLevel_group
 81052  #print axioms flowLevel_inner_self
 81053  #print axioms flowLevel_push
 81054  end
 81055  end ChatgptAudit
 81056  ''',
 81057      "TGLExt/ModularFlowPre.lean":
 81058  r'''-- ---------------------------------------------------------------------
 81059  -- PEDRA DA BANCADA CHATGPT (05/09/2026) — transposta em 05/09/2026
 81060  -- Procedencia: C:\IALD\Central de Patentes\Chatgpt (bancada da outra sessao,
 81061  --   sob direcao do operador; TUNEL\TUNEL_PROTOCOLO.md).
 81062  -- Auditoria da gerencia (sessao Claude d554e796, 05/09/2026): recompilacao
 81063  --   independente 20/20 exit 0; sonda #print axioms dos teoremas de manchete =
 81064  --   [propext, Classical.choice, Quot.sound]; zero sorry; enunciados conferidos.
 81065  -- Transposicao MECANICA: apenas (a) este cabecalho, (b) "import TGLExt" (root)
 81066  --   expandido no bloco de imports da epoca, (c) imports internos da bancada
 81067  --   prefixados com TGLExt. — nada mais foi alterado. Namespace ChatgptAudit
 81068  --   PRESERVADO como marca de procedencia.
 81069  -- Estatuto: [REAL — Lean] analise modular da torre produto (S, J·S, Delta,
 81070  --   Delta^{it}, invariancia do bicomutante). NAO move gate; NAO e fisica;
 81071  --   NOT_FALSIFIED nunca e CONFIRMED.
 81072  -- ---------------------------------------------------------------------
 81073  import TGLExt.ModularFlowLevel
 81074  
 81075  set_option autoImplicit false
 81076  set_option maxHeartbeats 600000
 81077  
 81078  namespace ChatgptAudit
 81079  open TGLExt
 81080  noncomputable section
 81081  variable {P : SiteProfile}
 81082  
 81083  def flowPre (P : SiteProfile) (t : ℝ) : TowerPre P → TowerPre P :=
 81084    Quotient.map (fun x : TowerPt => (⟨x.1, flowLevel P t x.1 x.2⟩ : TowerPt)) (by
 81085      rintro x y ⟨K, hx, hy, heq⟩
 81086      refine ⟨K, hx, hy, ?_⟩
 81087      show tPush hx (flowLevel P t x.1 x.2) = tPush hy (flowLevel P t y.1 y.2)
 81088      rw [← flowLevel_push, ← flowLevel_push, heq])
 81089  
 81090  theorem flowPre_tof (t : ℝ) (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 81091      flowPre P t (tof P N a) = tof P N (flowLevel P t N a) := rfl
 81092  
 81093  theorem flowPre_add (t : ℝ) (x y : TowerPre P) :
 81094      flowPre P t (x+y) = flowPre P t x + flowPre P t y := by
 81095    obtain ⟨N,a,rfl⟩ := exists_tof x
 81096    obtain ⟨M,b,rfl⟩ := exists_tof y
 81097    rw [tof_add_hetero, flowPre_tof, flowPre_tof, flowPre_tof, tof_add_hetero]
 81098    congr 1
 81099    rw [flowLevel_add, flowLevel_push, flowLevel_push]
 81100  
 81101  theorem flowPre_smul (t : ℝ) (c : ℂ) (x : TowerPre P) :
 81102      flowPre P t (c • x) = c • flowPre P t x := by
 81103    obtain ⟨N,a,rfl⟩ := exists_tof x
 81104    rw [tof_smul, flowPre_tof, flowPre_tof, tof_smul, flowLevel_smul]
 81105  
 81106  theorem flowPre_zero (t : ℝ) : flowPre P t 0 = 0 := by
 81107    have h := flowPre_smul (P := P) t 0 (0 : TowerPre P)
 81108    simpa using h
 81109  
 81110  theorem flowPre_norm (t : ℝ) (x : TowerPre P) : ‖flowPre P t x‖ = ‖x‖ := by
 81111    obtain ⟨N,a,rfl⟩ := exists_tof x
 81112    have hi : inner ℂ (flowPre P t (tof P N a)) (flowPre P t (tof P N a)) =
 81113        inner ℂ (tof P N a) (tof P N a) := by
 81114      rw [flowPre_tof, towerPre_inner_def, towerPre_inner_def,
 81115        innerPre_tof_same, innerPre_tof_same, flowLevel_inner_self]
 81116    have hs : ‖flowPre P t (tof P N a)‖ ^ 2 = ‖tof P N a‖ ^ 2 := by
 81117      rw [norm_sq_eq_re_inner (𝕜 := ℂ), norm_sq_eq_re_inner (𝕜 := ℂ), hi]
 81118    nlinarith [norm_nonneg (flowPre P t (tof P N a)), norm_nonneg (tof P N a)]
 81119  
 81120  def flowPreLinear (P : SiteProfile) (t : ℝ) : TowerPre P →ₗ[ℂ] TowerPre P where
 81121    toFun := flowPre P t
 81122    map_add' := flowPre_add t
 81123    map_smul' := by intro c x; exact flowPre_smul t c x
 81124  
 81125  theorem flowPre_isometry (t : ℝ) : Isometry (flowPre P t) := by
 81126    apply Isometry.of_dist_eq
 81127    intro x y
 81128    rw [dist_eq_norm, dist_eq_norm]
 81129    have h := (flowPreLinear P t).map_sub x y
 81130    change flowPre P t (x-y) = flowPre P t x - flowPre P t y at h
 81131    rw [← h, flowPre_norm]
 81132  
 81133  theorem flowPre_group (s t : ℝ) (x : TowerPre P) :
 81134      flowPre P s (flowPre P t x) = flowPre P (s+t) x := by
 81135    obtain ⟨N,a,rfl⟩ := exists_tof x
 81136    rw [flowPre_tof, flowPre_tof, flowPre_tof, flowLevel_group]
 81137  
 81138  theorem flowPre_zero_time (x : TowerPre P) : flowPre P 0 x = x := by
 81139    obtain ⟨N,a,rfl⟩ := exists_tof x
 81140    rw [flowPre_tof, flowLevel_zero_time]
 81141  
 81142  #print axioms flowPre
 81143  #print axioms flowPre_isometry
 81144  #print axioms flowPre_group
 81145  end
 81146  end ChatgptAudit
 81147  ''',
 81148      "TGLExt/ModularFlowHilbert.lean":
 81149  r'''-- ---------------------------------------------------------------------
 81150  -- PEDRA DA BANCADA CHATGPT (05/09/2026) — transposta em 05/09/2026
 81151  -- Procedencia: C:\IALD\Central de Patentes\Chatgpt (bancada da outra sessao,
 81152  --   sob direcao do operador; TUNEL\TUNEL_PROTOCOLO.md).
 81153  -- Auditoria da gerencia (sessao Claude d554e796, 05/09/2026): recompilacao
 81154  --   independente 20/20 exit 0; sonda #print axioms dos teoremas de manchete =
 81155  --   [propext, Classical.choice, Quot.sound]; zero sorry; enunciados conferidos.
 81156  -- Transposicao MECANICA: apenas (a) este cabecalho, (b) "import TGLExt" (root)
 81157  --   expandido no bloco de imports da epoca, (c) imports internos da bancada
 81158  --   prefixados com TGLExt. — nada mais foi alterado. Namespace ChatgptAudit
 81159  --   PRESERVADO como marca de procedencia.
 81160  -- Estatuto: [REAL — Lean] analise modular da torre produto (S, J·S, Delta,
 81161  --   Delta^{it}, invariancia do bicomutante). NAO move gate; NAO e fisica;
 81162  --   NOT_FALSIFIED nunca e CONFIRMED.
 81163  -- ---------------------------------------------------------------------
 81164  import TGLExt.ModularFlowPre
 81165  
 81166  set_option autoImplicit false
 81167  set_option maxHeartbeats 600000
 81168  
 81169  namespace ChatgptAudit
 81170  open TGLExt UniformSpace
 81171  noncomputable section
 81172  variable {P : SiteProfile}
 81173  
 81174  def modularFlow (P : SiteProfile) (t : ℝ) : TowerHilbert P → TowerHilbert P :=
 81175    Completion.map (flowPre P t)
 81176  
 81177  theorem modularFlow_continuous (t : ℝ) : Continuous (modularFlow P t) :=
 81178    Completion.continuous_map
 81179  
 81180  theorem modularFlow_coe (t : ℝ) (x : TowerPre P) :
 81181      modularFlow P t (x : TowerHilbert P) = ((flowPre P t x : TowerPre P) : TowerHilbert P) :=
 81182    Completion.map_coe (flowPre_isometry t).uniformContinuous x
 81183  
 81184  theorem modularFlow_group (s t : ℝ) (x : TowerHilbert P) :
 81185      modularFlow P s (modularFlow P t x) = modularFlow P (s+t) x := by
 81186    refine Completion.induction_on x (isClosed_eq
 81187      ((modularFlow_continuous s).comp (modularFlow_continuous t))
 81188      (modularFlow_continuous (s+t))) ?_
 81189    intro a
 81190    rw [modularFlow_coe, modularFlow_coe, flowPre_group, modularFlow_coe]
 81191  
 81192  theorem modularFlow_zero_time (x : TowerHilbert P) : modularFlow P 0 x = x := by
 81193    refine Completion.induction_on x (isClosed_eq (modularFlow_continuous 0) continuous_id) ?_
 81194    intro a
 81195    rw [modularFlow_coe, flowPre_zero_time]
 81196  
 81197  theorem modularFlow_norm (t : ℝ) (x : TowerHilbert P) : ‖modularFlow P t x‖ = ‖x‖ := by
 81198    refine Completion.induction_on x (isClosed_eq
 81199      (continuous_norm.comp (modularFlow_continuous t)) continuous_norm) ?_
 81200    intro a
 81201    rw [modularFlow_coe, Completion.norm_coe, Completion.norm_coe, flowPre_norm]
 81202  
 81203  theorem modularFlow_add (t : ℝ) (x y : TowerHilbert P) :
 81204      modularFlow P t (x+y) = modularFlow P t x + modularFlow P t y := by
 81205    refine Completion.induction_on₂ x y (isClosed_eq
 81206      ((modularFlow_continuous t).comp (continuous_fst.add continuous_snd))
 81207      (((modularFlow_continuous t).comp continuous_fst).add
 81208        ((modularFlow_continuous t).comp continuous_snd))) ?_
 81209    intro a b
 81210    rw [← Completion.coe_add, modularFlow_coe, flowPre_add,
 81211      Completion.coe_add, modularFlow_coe, modularFlow_coe]
 81212  
 81213  theorem modularFlow_smul (t : ℝ) (c : ℂ) (x : TowerHilbert P) :
 81214      modularFlow P t (c • x) = c • modularFlow P t x := by
 81215    refine Completion.induction_on x (isClosed_eq
 81216      ((modularFlow_continuous t).comp (continuous_const.smul continuous_id))
 81217      (continuous_const.smul (modularFlow_continuous t))) ?_
 81218    intro a
 81219    rw [← Completion.coe_smul, modularFlow_coe, flowPre_smul,
 81220      Completion.coe_smul, modularFlow_coe]
 81221  
 81222  def modularFlowLinear (P : SiteProfile) (t : ℝ) : TowerHilbert P →ₗ[ℂ] TowerHilbert P where
 81223    toFun := modularFlow P t
 81224    map_add' := modularFlow_add t
 81225    map_smul' := by intro c x; exact modularFlow_smul t c x
 81226  
 81227  def modularFlowIsometry (P : SiteProfile) (t : ℝ) : TowerHilbert P →ₗᵢ[ℂ] TowerHilbert P where
 81228    toLinearMap := modularFlowLinear P t
 81229    norm_map' := modularFlow_norm t
 81230  
 81231  theorem modularFlow_inverse (t : ℝ) (x : TowerHilbert P) :
 81232      modularFlow P (-t) (modularFlow P t x) = x := by
 81233    rw [modularFlow_group, neg_add_cancel, modularFlow_zero_time]
 81234  
 81235  def modularFlowUnitary (P : SiteProfile) (t : ℝ) : TowerHilbert P ≃ₗᵢ[ℂ] TowerHilbert P :=
 81236    { modularFlowIsometry P t with
 81237      invFun := modularFlow P (-t)
 81238      left_inv := modularFlow_inverse t
 81239      right_inv := by
 81240        intro x
 81241        change modularFlow P t (modularFlow P (-t) x) = x
 81242        rw [modularFlow_group, add_neg_cancel, modularFlow_zero_time] }
 81243  
 81244  theorem modularFlow_local_continuous (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 81245      Continuous (fun t : ℝ => modularFlow P t ((tof P N a : TowerPre P) : TowerHilbert P)) := by
 81246    have h := (levelEmbedding P N).continuous_of_finiteDimensional.comp
 81247      (flowLevel_continuous (P := P) N a)
 81248    simp only [modularFlow_coe, flowPre_tof]
 81249    exact h
 81250  
 81251  /-- Continuidade forte por aproximação local uniforme em t, usando norma unitária. -/
 81252  theorem modularFlow_strongly_continuous (x : TowerHilbert P) :
 81253      Continuous (fun t : ℝ => modularFlow P t x) := by
 81254    apply continuous_iff_continuousAt.mpr
 81255    intro s
 81256    rw [Metric.continuousAt_iff]
 81257    intro ε hε
 81258    obtain ⟨v,hv⟩ := Metric.denseRange_iff.mp (towerPre_denseRange (P := P)) x
 81259      (ε/3) (by positivity)
 81260    obtain ⟨N,a,rfl⟩ := exists_tof v
 81261    let z : TowerHilbert P := ((tof P N a : TowerPre P) : TowerHilbert P)
 81262    have hc : ContinuousAt (fun t : ℝ => modularFlow P t z) s :=
 81263      (modularFlow_local_continuous (P := P) N a).continuousAt
 81264    obtain ⟨δ,hδ,hlocal⟩ := Metric.continuousAt_iff.mp hc (ε/3) (by positivity)
 81265    refine ⟨δ,hδ,fun t ht => ?_⟩
 81266    have hd1 : dist (modularFlow P t x) (modularFlow P t z) = dist x z :=
 81267      (modularFlowIsometry P t).isometry.dist_eq x z
 81268    have hd2 : dist (modularFlow P s z) (modularFlow P s x) = dist x z := by
 81269      exact ((modularFlowIsometry P s).isometry.dist_eq z x).trans (dist_comm z x)
 81270    have htriangle := dist_triangle (modularFlow P t x) (modularFlow P t z) (modularFlow P s x)
 81271    have htriangle2 := dist_triangle (modularFlow P t z) (modularFlow P s z) (modularFlow P s x)
 81272    have hloc : dist (modularFlow P t z) (modularFlow P s z) < ε/3 := hlocal ht
 81273    rw [hd1] at htriangle
 81274    rw [hd2] at htriangle2
 81275    have hv' : dist x z < ε/3 := hv
 81276    linarith
 81277  
 81278  #print axioms modularFlow_group
 81279  #print axioms modularFlowUnitary
 81280  #print axioms modularFlow_strongly_continuous
 81281  end
 81282  end ChatgptAudit
 81283  ''',
 81284      "TGLExt/ModularFlowAlgebra.lean":
 81285  r'''-- ---------------------------------------------------------------------
 81286  -- PEDRA DA BANCADA CHATGPT (05/09/2026) — transposta em 05/09/2026
 81287  -- Procedencia: C:\IALD\Central de Patentes\Chatgpt (bancada da outra sessao,
 81288  --   sob direcao do operador; TUNEL\TUNEL_PROTOCOLO.md).
 81289  -- Auditoria da gerencia (sessao Claude d554e796, 05/09/2026): recompilacao
 81290  --   independente 20/20 exit 0; sonda #print axioms dos teoremas de manchete =
 81291  --   [propext, Classical.choice, Quot.sound]; zero sorry; enunciados conferidos.
 81292  -- Transposicao MECANICA: apenas (a) este cabecalho, (b) "import TGLExt" (root)
 81293  --   expandido no bloco de imports da epoca, (c) imports internos da bancada
 81294  --   prefixados com TGLExt. — nada mais foi alterado. Namespace ChatgptAudit
 81295  --   PRESERVADO como marca de procedencia.
 81296  -- Estatuto: [REAL — Lean] analise modular da torre produto (S, J·S, Delta,
 81297  --   Delta^{it}, invariancia do bicomutante). NAO move gate; NAO e fisica;
 81298  --   NOT_FALSIFIED nunca e CONFIRMED.
 81299  -- ---------------------------------------------------------------------
 81300  import TGLExt.ModularFlowHilbert
 81301  
 81302  set_option autoImplicit false
 81303  set_option maxHeartbeats 600000
 81304  
 81305  namespace ChatgptAudit
 81306  open TGLExt Matrix UniformSpace
 81307  noncomputable section
 81308  variable {P : SiteProfile}
 81309  
 81310  theorem modularPhase_cocycle (t a b c : ℝ) :
 81311      modularPhase t (a-b) * modularPhase t (b-c) = modularPhase t (a-c) := by
 81312    unfold modularPhase
 81313    rw [← Complex.exp_add]
 81314    congr 1
 81315    push_cast
 81316    ring
 81317  
 81318  theorem flowLevel_mul (t : ℝ) (N : ℕ) (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 81319      flowLevel P t N (a*b) = flowLevel P t N a * flowLevel P t N b := by
 81320    ext i k
 81321    simp only [flowLevel, Matrix.mul_apply, Finset.mul_sum]
 81322    apply Finset.sum_congr rfl
 81323    intro j _
 81324    rw [← modularPhase_cocycle t (Real.log (towerW P N i))
 81325      (Real.log (towerW P N j)) (Real.log (towerW P N k))]
 81326    ring
 81327  
 81328  theorem flowPre_lmul (t : ℝ) {N : ℕ} (a : Matrix (chainIdx N) (chainIdx N) ℂ)
 81329      (v : TowerPre P) : flowPre P t (lmulPre P a v) =
 81330        lmulPre P (flowLevel P t N a) (flowPre P t v) := by
 81331    obtain ⟨M,b,rfl⟩ := exists_tof v
 81332    rw [lmulPre_tof_at (K := N ⊔ M) le_sup_left le_sup_right,
 81333      flowPre_tof, flowPre_tof,
 81334      lmulPre_tof_at (K := N ⊔ M) le_sup_left le_sup_right]
 81335    congr 1
 81336    rw [flowLevel_mul, flowLevel_push, flowLevel_push]
 81337  
 81338  theorem modularFlow_intertwines (t : ℝ) {N : ℕ}
 81339      (a : Matrix (chainIdx N) (chainIdx N) ℂ) (x : TowerHilbert P) :
 81340      modularFlow P t (towerPi P a x) = towerPi P (flowLevel P t N a) (modularFlow P t x) := by
 81341    refine Completion.induction_on x (isClosed_eq
 81342      ((modularFlow_continuous t).comp (towerPi P a).continuous)
 81343      ((towerPi P (flowLevel P t N a)).continuous.comp (modularFlow_continuous t))) ?_
 81344    intro v
 81345    rw [towerPi_coe, modularFlow_coe, flowPre_lmul, modularFlow_coe, towerPi_coe]
 81346  
 81347  def modularConjugation (P : SiteProfile) (t : ℝ) :
 81348      (TowerHilbert P →L[ℂ] TowerHilbert P) ≃⋆ₐ[ℂ] (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 81349    (modularFlowUnitary P t).conjStarAlgEquiv
 81350  
 81351  theorem modularConjugation_local (t : ℝ) {N : ℕ}
 81352      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 81353      modularConjugation P t (towerPi P a) = towerPi P (flowLevel P t N a) := by
 81354    ext x
 81355    change modularFlow P t (towerPi P a (modularFlow P (-t) x)) = _
 81356    rw [modularFlow_intertwines, modularFlow_group, add_neg_cancel, modularFlow_zero_time]
 81357  
 81358  theorem modularConjugation_towerImage (t : ℝ)
 81359      (a : TowerHilbert P →L[ℂ] TowerHilbert P) :
 81360      a ∈ towerImage P ↔ modularConjugation P t a ∈ towerImage P := by
 81361    constructor
 81362    · rintro ⟨N,b,rfl⟩
 81363      rw [modularConjugation_local]
 81364      exact towerPi_mem_towerImage _
 81365    · rintro ⟨N,b,hb⟩
 81366      refine ⟨N,flowLevel P (-t) N b,?_⟩
 81367      apply (modularConjugation P t).injective
 81368      change modularConjugation P t a = modularConjugation P t (towerPi P (flowLevel P (-t) N b))
 81369      rw [hb, modularConjugation_local, flowLevel_group, add_neg_cancel, flowLevel_zero_time]
 81370  
 81371  theorem centralizer_transport
 81372      (e : (TowerHilbert P →L[ℂ] TowerHilbert P) ≃⋆ₐ[ℂ]
 81373        (TowerHilbert P →L[ℂ] TowerHilbert P))
 81374      (s : Set (TowerHilbert P →L[ℂ] TowerHilbert P))
 81375      (hs : ∀ a, a ∈ s ↔ e a ∈ s)
 81376      (a : TowerHilbert P →L[ℂ] TowerHilbert P) :
 81377      a ∈ StarSubalgebra.centralizer ℂ s ↔ e a ∈ StarSubalgebra.centralizer ℂ s := by
 81378    simp only [StarSubalgebra.mem_centralizer_iff]
 81379    constructor
 81380    · intro ha b hb
 81381      have hpre : e.symm b ∈ s := (hs _).mpr (by simpa using hb)
 81382      obtain ⟨h1,h2⟩ := ha (e.symm b) hpre
 81383      exact ⟨by simpa only [map_mul, StarAlgEquiv.apply_symm_apply] using congrArg e h1,
 81384        by simpa only [map_mul, map_star, StarAlgEquiv.apply_symm_apply] using congrArg e h2⟩
 81385    · intro ha b hb
 81386      obtain ⟨h1,h2⟩ := ha (e b) ((hs b).mp hb)
 81387      constructor
 81388      · apply e.injective
 81389        change e (b*a) = e (a*b)
 81390        simpa only [map_mul] using h1
 81391      · apply e.injective
 81392        change e (star b*a) = e (a*star b)
 81393        simpa only [map_mul, map_star] using h2
 81394  
 81395  /-- A invariância modular é construída sobre o bicomutante efetivo da torre. -/
 81396  theorem modularConjugation_preserves_factor (P : SiteProfile) (t : ℝ)
 81397      (a : TowerHilbert P →L[ℂ] TowerHilbert P) :
 81398      a ∈ theFactorObject P ↔ modularConjugation P t a ∈ theFactorObject P := by
 81399    exact centralizer_transport (modularConjugation P t) _
 81400      (centralizer_transport (modularConjugation P t) (towerImage P)
 81401        (modularConjugation_towerImage t)) a
 81402  
 81403  #print axioms modularFlow_intertwines
 81404  #print axioms modularConjugation_local
 81405  #print axioms modularConjugation_preserves_factor
 81406  end
 81407  end ChatgptAudit
 81408  ''',
 81409      "TGLExt/ModularFlowSpectrum.lean":
 81410  r'''-- ---------------------------------------------------------------------
 81411  -- PEDRA DA BANCADA CHATGPT (05/09/2026) — transposta em 05/09/2026
 81412  -- Procedencia: C:\IALD\Central de Patentes\Chatgpt (bancada da outra sessao,
 81413  --   sob direcao do operador; TUNEL\TUNEL_PROTOCOLO.md).
 81414  -- Auditoria da gerencia (sessao Claude d554e796, 05/09/2026): recompilacao
 81415  --   independente 20/20 exit 0; sonda #print axioms dos teoremas de manchete =
 81416  --   [propext, Classical.choice, Quot.sound]; zero sorry; enunciados conferidos.
 81417  -- Transposicao MECANICA: apenas (a) este cabecalho, (b) "import TGLExt" (root)
 81418  --   expandido no bloco de imports da epoca, (c) imports internos da bancada
 81419  --   prefixados com TGLExt. — nada mais foi alterado. Namespace ChatgptAudit
 81420  --   PRESERVADO como marca de procedencia.
 81421  -- Estatuto: [REAL — Lean] analise modular da torre produto (S, J·S, Delta,
 81422  --   Delta^{it}, invariancia do bicomutante). NAO move gate; NAO e fisica;
 81423  --   NOT_FALSIFIED nunca e CONFIRMED.
 81424  -- ---------------------------------------------------------------------
 81425  import TGLExt.ModularFlowAlgebra
 81426  
 81427  set_option autoImplicit false
 81428  set_option maxHeartbeats 600000
 81429  
 81430  namespace ChatgptAudit
 81431  open TGLExt Matrix UniformSpace
 81432  noncomputable section
 81433  variable {P : SiteProfile}
 81434  
 81435  def localEigenvalue (P : SiteProfile) (N : ℕ) (i j : chainIdx N) : ℝ :=
 81436    towerW P N i / towerW P N j
 81437  
 81438  theorem localEigenvalue_pos (N : ℕ) (i j : chainIdx N) : 0 < localEigenvalue P N i j :=
 81439    div_pos (towerW_pos P N i) (towerW_pos P N j)
 81440  
 81441  theorem deltaLevel_entry (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) (i j : chainIdx N) :
 81442      towerDeltaLevel P N a i j = (localEigenvalue P N i j : ℂ) * a i j := by
 81443    unfold towerDeltaLevel rhoMat rhoMatInv localEigenvalue
 81444    simp only [diagonal_mul, mul_diagonal]
 81445    push_cast
 81446    ring
 81447  
 81448  theorem deltaLevel_single (N : ℕ) (i j : chainIdx N) :
 81449      towerDeltaLevel P N (Matrix.single i j 1) =
 81450        (localEigenvalue P N i j : ℂ) • Matrix.single i j 1 := by
 81451    ext k l
 81452    rw [deltaLevel_entry]
 81453    by_cases h : i = k ∧ j = l
 81454    · obtain ⟨rfl,rfl⟩ := h
 81455      simp
 81456    · simp [h]
 81457  
 81458  theorem flowLevel_single (t : ℝ) (N : ℕ) (i j : chainIdx N) :
 81459      flowLevel P t N (Matrix.single i j 1) =
 81460        modularPhase t (Real.log (localEigenvalue P N i j)) • Matrix.single i j 1 := by
 81461    ext k l
 81462    by_cases h : i = k ∧ j = l
 81463    · obtain ⟨rfl,rfl⟩ := h
 81464      simp [flowLevel, localEigenvalue, Real.log_div (ne_of_gt (towerW_pos P N i))
 81465        (ne_of_gt (towerW_pos P N j))]
 81466    · simp [flowLevel, h]
 81467  
 81468  def localEigenvector (P : SiteProfile) (N : ℕ) (i j : chainIdx N) : TowerHilbert P :=
 81469    ((tof P N (Matrix.single i j 1) : TowerPre P) : TowerHilbert P)
 81470  
 81471  theorem localEigenvector_mem (N : ℕ) (i j : chainIdx N) :
 81472      localEigenvector P N i j ∈ modularSquareDomain P :=
 81473    levelSpace_mem_squareDomain (N := N) ⟨Matrix.single i j 1, rfl⟩
 81474  
 81475  theorem delta_eigenvector (N : ℕ) (i j : chainIdx N) :
 81476      towerDeltaClosed P ⟨localEigenvector P N i j, localEigenvector_mem N i j⟩ =
 81477        (localEigenvalue P N i j : ℂ) • localEigenvector P N i j := by
 81478    change towerDeltaClosed P ⟨((tof P N (Matrix.single i j 1) : TowerPre P) : TowerHilbert P),
 81479      levelSpace_mem_squareDomain (N := N) ⟨Matrix.single i j 1, rfl⟩⟩ = _
 81480    rw [square_local, deltaLevel_single, ← tof_smul, Completion.coe_smul]
 81481    rfl
 81482  
 81483  theorem modularFlow_eigenvector (t : ℝ) (N : ℕ) (i j : chainIdx N) :
 81484      modularFlow P t (localEigenvector P N i j) =
 81485        modularPhase t (Real.log (localEigenvalue P N i j)) • localEigenvector P N i j := by
 81486    unfold localEigenvector
 81487    rw [modularFlow_coe, flowPre_tof, flowLevel_single, ← tof_smul, Completion.coe_smul]
 81488  
 81489  def localEigenvectors (P : SiteProfile) : Set (TowerHilbert P) :=
 81490    {x | ∃ (N : ℕ) (i j : chainIdx N), x = localEigenvector P N i j}
 81491  
 81492  theorem level_mem_eigenspan (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 81493      levelEmbedding P N a ∈ Submodule.span ℂ (localEigenvectors P) := by
 81494    rw [Matrix.matrix_eq_sum_single a]
 81495    simp only [map_sum]
 81496    apply Submodule.sum_mem
 81497    intro i _
 81498    apply Submodule.sum_mem
 81499    intro j _
 81500    have hs : Matrix.single i j (a i j) = (a i j) • Matrix.single i j (1 : ℂ) := by
 81501      ext k l
 81502      by_cases h : i = k ∧ j = l <;> simp [h]
 81503    rw [hs, map_smul]
 81504    apply Submodule.smul_mem
 81505    exact Submodule.subset_span ⟨N,i,j,rfl⟩
 81506  
 81507  theorem localEigenvectors_total :
 81508      Dense (Submodule.span ℂ (localEigenvectors P) : Set (TowerHilbert P)) := by
 81509    apply Dense.mono ?_ (towerPre_denseRange (P := P))
 81510    rintro _ ⟨v,rfl⟩
 81511    obtain ⟨N,a,rfl⟩ := exists_tof v
 81512    exact level_mem_eigenspan N a
 81513  
 81514  /-- Unicidade do multiplicador espectral limitado na família total de autovetores de Δ. -/
 81515  theorem modularFlow_spectral_unique (t : ℝ)
 81516      (T : TowerHilbert P →L[ℂ] TowerHilbert P)
 81517      (hT : ∀ (N : ℕ) (i j : chainIdx N), T (localEigenvector P N i j) =
 81518        modularPhase t (Real.log (localEigenvalue P N i j)) • localEigenvector P N i j) :
 81519      ∀ x : TowerHilbert P, T x = modularFlow P t x := by
 81520    have hspan : ∀ x ∈ Submodule.span ℂ (localEigenvectors P), T x = modularFlow P t x := by
 81521      intro x hx
 81522      induction hx using Submodule.span_induction with
 81523      | mem x hx =>
 81524        obtain ⟨N,i,j,rfl⟩ := hx
 81525        exact (hT N i j).trans (modularFlow_eigenvector t N i j).symm
 81526      | zero =>
 81527        rw [map_zero]
 81528        exact (map_zero (modularFlowLinear P t)).symm
 81529      | add x y hx hy hxe hye => rw [map_add, modularFlow_add, hxe, hye]
 81530      | smul c x hx he => rw [map_smul, modularFlow_smul, he]
 81531    have hclosed : IsClosed {x : TowerHilbert P | T x = modularFlow P t x} :=
 81532      isClosed_eq T.continuous (modularFlow_continuous t)
 81533    intro x
 81534    exact closure_minimal hspan hclosed (localEigenvectors_total (P := P) x)
 81535  
 81536  #print axioms delta_eigenvector
 81537  #print axioms modularFlow_eigenvector
 81538  #print axioms localEigenvectors_total
 81539  #print axioms modularFlow_spectral_unique
 81540  end
 81541  end ChatgptAudit
 81542  ''',
 81543      "TGLExt/ModularPower.lean":
 81544  r'''-- ---------------------------------------------------------------------
 81545  -- PEDRA DA BANCADA CHATGPT (05/09/2026) — transposta em 05/09/2026
 81546  -- Procedencia: C:\IALD\Central de Patentes\Chatgpt (bancada da outra sessao,
 81547  --   sob direcao do operador; TUNEL\TUNEL_PROTOCOLO.md).
 81548  -- Auditoria da gerencia (sessao Claude d554e796, 05/09/2026): recompilacao
 81549  --   independente 20/20 exit 0; sonda #print axioms dos teoremas de manchete =
 81550  --   [propext, Classical.choice, Quot.sound]; zero sorry; enunciados conferidos.
 81551  -- Transposicao MECANICA: apenas (a) este cabecalho, (b) "import TGLExt" (root)
 81552  --   expandido no bloco de imports da epoca, (c) imports internos da bancada
 81553  --   prefixados com TGLExt. — nada mais foi alterado. Namespace ChatgptAudit
 81554  --   PRESERVADO como marca de procedencia.
 81555  -- Estatuto: [REAL — Lean] analise modular da torre produto (S, J·S, Delta,
 81556  --   Delta^{it}, invariancia do bicomutante). NAO move gate; NAO e fisica;
 81557  --   NOT_FALSIFIED nunca e CONFIRMED.
 81558  -- ---------------------------------------------------------------------
 81559  import TGLExt.ModularFlowSpectrum
 81560  
 81561  set_option autoImplicit false
 81562  set_option maxHeartbeats 600000
 81563  
 81564  namespace ChatgptAudit
 81565  open TGLExt Matrix
 81566  noncomputable section
 81567  variable {P : SiteProfile}
 81568  
 81569  /-- Potência imaginária construída pelo multiplicador espectral λ ↦ exp(it log λ).
 81570      A caracterização na família total de autovetores foi provada em ModularFlowSpectrum. -/
 81571  abbrev deltaImaginaryPower (P : SiteProfile) (t : ℝ) := modularFlowUnitary P t
 81572  
 81573  theorem deltaImaginaryPower_spectral (P : SiteProfile) (t : ℝ) :
 81574      (∀ (N : ℕ) (i j : chainIdx N),
 81575        deltaImaginaryPower P t (localEigenvector P N i j) =
 81576          modularPhase t (Real.log (localEigenvalue P N i j)) • localEigenvector P N i j) ∧
 81577      (∀ T : TowerHilbert P →L[ℂ] TowerHilbert P,
 81578        (∀ (N : ℕ) (i j : chainIdx N), T (localEigenvector P N i j) =
 81579          modularPhase t (Real.log (localEigenvalue P N i j)) • localEigenvector P N i j) →
 81580        ∀ x, T x = deltaImaginaryPower P t x) :=
 81581    ⟨fun N i j => modularFlow_eigenvector t N i j,
 81582      fun T hT => modularFlow_spectral_unique t T hT⟩
 81583  
 81584  theorem flowLevel_one (t : ℝ) (N : ℕ) :
 81585      flowLevel P t N (1 : Matrix (chainIdx N) (chainIdx N) ℂ) = 1 := by
 81586    ext i j
 81587    by_cases h : i = j
 81588    · subst j
 81589      simp [flowLevel, modularPhase]
 81590    · simp [flowLevel, Matrix.one_apply_ne h]
 81591  
 81592  theorem modularFlow_fixes_omega (t : ℝ) : modularFlow P t (hOmega P) = hOmega P := by
 81593    change modularFlow P t ((tof P 0 1 : TowerPre P) : TowerHilbert P) = _
 81594    rw [modularFlow_coe, flowPre_tof, flowLevel_one]
 81595    rfl
 81596  
 81597  theorem modularConjugation_preserves_state (t : ℝ)
 81598      (a : TowerHilbert P →L[ℂ] TowerHilbert P) :
 81599      omegaState P (modularConjugation P t a) = omegaState P a := by
 81600    change inner ℂ (hOmega P) (modularFlow P t (a (modularFlow P (-t) (hOmega P)))) = _
 81601    rw [modularFlow_fixes_omega]
 81602    have hi := (modularFlowIsometry P t).inner_map_map (hOmega P) (a (hOmega P))
 81603    change inner ℂ (modularFlow P t (hOmega P)) (modularFlow P t (a (hOmega P))) = _ at hi
 81604    rw [modularFlow_fixes_omega] at hi
 81605    exact hi
 81606  
 81607  theorem modular_power_group_and_continuity (P : SiteProfile) :
 81608      (∀ (s t : ℝ) (x : TowerHilbert P),
 81609        deltaImaginaryPower P s (deltaImaginaryPower P t x) = deltaImaginaryPower P (s+t) x) ∧
 81610      (∀ x : TowerHilbert P, Continuous (fun t : ℝ => deltaImaginaryPower P t x)) ∧
 81611      (∀ (t : ℝ) (a : TowerHilbert P →L[ℂ] TowerHilbert P),
````
