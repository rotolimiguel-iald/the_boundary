<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 71 de 542 · reading edition, part 71 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 92.604 a 94.239 do um.py; bytes [5696407, 5764881) da fonte (o original exato desta faixa: `curl -L -r 5696407-5764880 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0070.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0072.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0071.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 92604    have h11 := congrArg (fun A : LorentzGrp => A.1 1 1) h
 92605    have hp : (theParity).1 1 1 = -1 := by
 92606      show parityMat 1 1 = -1
 92607      unfold parityMat
 92608      simp [parityVec]
 92609    have ho : (1 : LorentzGrp).1 1 1 = 1 := by
 92610      rw [lorentzGrp_one_val]
 92611      simp
 92612    rw [hp, ho] at h11
 92613    norm_num at h11
 92614  
 92615  /-! ## D — o grupo de Poincaré: ℝ⁴ ⋊ O(1,3) -/
 92616  
 92617  /-- O GRUPO DE POINCARÉ: translação + Lorentz (as dez direções). -/
 92618  structure PoincareGroup where
 92619    tr : Fin 4 → ℝ
 92620    lor : LorentzGrp
 92621  
 92622  instance : One PoincareGroup := ⟨⟨0, 1⟩⟩
 92623  instance : Mul PoincareGroup :=
 92624    ⟨fun g h => ⟨g.tr + g.lor.1.mulVec h.tr, g.lor * h.lor⟩⟩
 92625  instance : Inv PoincareGroup :=
 92626    ⟨fun g => ⟨-(g.lor⁻¹.1.mulVec g.tr), g.lor⁻¹⟩⟩
 92627  
 92628  theorem poincare_mul_tr (g h : PoincareGroup) :
 92629      (g * h).tr = g.tr + g.lor.1.mulVec h.tr := rfl
 92630  
 92631  theorem poincare_mul_lor (g h : PoincareGroup) :
 92632      (g * h).lor = g.lor * h.lor := rfl
 92633  
 92634  theorem poincare_one_tr : (1 : PoincareGroup).tr = 0 := rfl
 92635  
 92636  theorem poincare_one_lor : (1 : PoincareGroup).lor = 1 := rfl
 92637  
 92638  theorem poincare_ext {g h : PoincareGroup}
 92639      (htr : g.tr = h.tr) (hlor : g.lor = h.lor) : g = h := by
 92640    cases g
 92641    cases h
 92642    simp only at htr hlor
 92643    rw [htr, hlor]
 92644  
 92645  /-- [KERNEL] ★★ POINCARÉ É UM GRUPO — o produto semidireto à mão. -/
 92646  instance : Group PoincareGroup where
 92647    mul_assoc g h k := by
 92648      apply poincare_ext
 92649      · show (g.tr + g.lor.1.mulVec h.tr)
 92650            + (g.lor * h.lor).1.mulVec k.tr
 92651          = g.tr + g.lor.1.mulVec (h.tr + h.lor.1.mulVec k.tr)
 92652        rw [lorentzGrp_mul_val, Matrix.mulVec_add, ← Matrix.mulVec_mulVec]
 92653        rw [add_assoc]
 92654      · show (g.lor * h.lor) * k.lor = g.lor * (h.lor * k.lor)
 92655        exact mul_assoc _ _ _
 92656    one_mul g := by
 92657      apply poincare_ext
 92658      · show (0 : Fin 4 → ℝ) + (1 : LorentzGrp).1.mulVec g.tr = g.tr
 92659        rw [lorentzGrp_one_val, Matrix.one_mulVec, zero_add]
 92660      · show (1 : LorentzGrp) * g.lor = g.lor
 92661        exact one_mul _
 92662    mul_one g := by
 92663      apply poincare_ext
 92664      · show g.tr + g.lor.1.mulVec (0 : Fin 4 → ℝ) = g.tr
 92665        rw [Matrix.mulVec_zero, add_zero]
 92666      · show g.lor * 1 = g.lor
 92667        exact mul_one _
 92668    inv_mul_cancel g := by
 92669      apply poincare_ext
 92670      · show -(g.lor⁻¹.1.mulVec g.tr) + g.lor⁻¹.1.mulVec g.tr = 0
 92671        exact neg_add_cancel _
 92672      · show g.lor⁻¹ * g.lor = 1
 92673        exact inv_mul_cancel _
 92674  
 92675  /-! ## E — a ação afim e a fidelidade das dez direções -/
 92676  
 92677  /-- a ação afim de Poincaré no espaço-tempo: x ↦ Λx + a. -/
 92678  def pAct (g : PoincareGroup) (x : Fin 4 → ℝ) : Fin 4 → ℝ :=
 92679    g.lor.1.mulVec x + g.tr
 92680  
 92681  theorem pAct_one (x : Fin 4 → ℝ) : pAct 1 x = x := by
 92682    unfold pAct
 92683    rw [poincare_one_tr, poincare_one_lor, lorentzGrp_one_val,
 92684      Matrix.one_mulVec, add_zero]
 92685  
 92686  theorem pAct_mul (g h : PoincareGroup) (x : Fin 4 → ℝ) :
 92687      pAct (g * h) x = pAct g (pAct h x) := by
 92688    unfold pAct
 92689    rw [poincare_mul_tr, poincare_mul_lor, lorentzGrp_mul_val,
 92690      ← Matrix.mulVec_mulVec, Matrix.mulVec_add]
 92691    abel
 92692  
 92693  /-- [KERNEL] ★★ A AÇÃO É FIEL: quem fixa TODOS os pontos do
 92694      espaço-tempo é a identidade — nenhuma das dez direções é cega. -/
 92695  theorem poincare_faithful (g : PoincareGroup)
 92696      (h : ∀ x, pAct g x = x) : g = 1 := by
 92697    have h0 := h 0
 92698    unfold pAct at h0
 92699    rw [Matrix.mulVec_zero, zero_add] at h0
 92700    have hL : ∀ x, g.lor.1.mulVec x = x := by
 92701      intro x
 92702      have hx := h x
 92703      unfold pAct at hx
 92704      rw [h0, add_zero] at hx
 92705      exact hx
 92706    have hM : g.lor.1 = 1 := by
 92707      apply Matrix.ext_of_mulVec_single
 92708      intro j
 92709      rw [hL (Pi.single j 1), Matrix.one_mulVec]
 92710    apply poincare_ext
 92711    · rw [h0, poincare_one_tr]
 92712    · rw [poincare_one_lor]
 92713      exact Subtype.ext hM
 92714  
 92715  /-- [KERNEL] ★ a translação pura move TODO ponto (a ≠ 0). -/
 92716  theorem translation_moves (a : Fin 4 → ℝ) (ha : a ≠ 0) (x : Fin 4 → ℝ) :
 92717      pAct ⟨a, 1⟩ x ≠ x := by
 92718    unfold pAct
 92719    intro h
 92720    apply ha
 92721    have h1 : (1 : LorentzGrp).1.mulVec x + a = x := h
 92722    rw [lorentzGrp_one_val, Matrix.one_mulVec] at h1
 92723    have h2 := congrArg (fun v => v - x) h1
 92724    simpa using h2
 92725  
 92726  end
 92727  
 92728  end TGLExt
 92729  ''',
 92730      "TGLExt/PoincareWitness.lean":
 92731  r'''import TGLExt.PoincareGroup
 92732  
 92733  set_option autoImplicit false
 92734  set_option linter.unusedSectionVars false
 92735  set_option maxHeartbeats 1000000
 92736  
 92737  /-!
 92738  # A TESTEMUNHA DE POINCARÉ: as dez direções agem na rede — e a fibra sente
 92739    [TGLExt — v116, o incremento 38 do programa SemifiniteAnalysis]
 92740  
 92741  O v114 fez a fibra sentir UM flip (ℤ × ℤ/2). Esta pedra troca o grupo
 92742  de brinquedo pelo GRUPO DE POINCARÉ inteiro (v116, à mão):
 92743  
 92744  * `PoinRegion` = (ℝ⁴) × ℕ — a base é o ESPAÇO-TEMPO (não mais ℤ);
 92745    Poincaré age pela ação afim x ↦ Λx + a; o eixo ℕ é a isotonia
 92746    (caudas ∞-dim do v106);
 92747  * ★★ `thePoincareNet` — PhysicalNetData com G = PoincareGroup: as DEZ
 92748    direções agem nas regiões; a fibra representa o setor DESCONEXO
 92749    (det Λ = −1 ⟹ flip genuíno; det Λ = 1 ⟹ identidade);
 92750  * ★★★ `thePoincareWitness : FullWitnessData` — A TESTEMUNHA COM O
 92751    GRUPO DE POINCARÉ GENUÍNO habitada, sob nome NÃO-reservado (lei de
 92752    grupo, monotonia, não-trivialidade, lei do fluxo, covariância);
 92753  * ★★ `poincare_witness_fiber_sensitive` — A FIBRA SENTE POINCARÉ:
 92754    a PARIDADE (0, P) FIXA a região da origem e MOVE a fibra
 92755    (flip e₀ = −e₀ ≠ e₀) — o teste do v114, agora com o grupo real;
 92756  * ★★ `poincare_witness_boost_moves` — o BOOST move as regiões
 92757    (sinh χ ≠ 0); ★★ `poincare_witness_faithful` — quem fixa TODAS as
 92758    regiões é a identidade: NENHUMA das dez direções é cega na rede;
 92759  * ★ `proper_sector_fibers_blind` — HONESTIDADE COMO TEOREMA: neste
 92760    habitante o setor próprio (det = 1) age trivialmente nas fibras — a
 92761    representação fibrada fatora pela paridade. A representação unitária
 92762    FIEL do setor conexo é ∞-dim (não há rep unitária f.d. de boosts) e
 92763    segue NOMEADA com III₁: é exatamente o resíduo do V2, que continua
 92764    RESERVADO (lição v103, sétima aplicação).
 92765  
 92766  β jamais literal. Sem sorry, sem axiom.
 92767  -/
 92768  
 92769  namespace TGLExt
 92770  
 92771  open scoped Classical
 92772  
 92773  noncomputable section
 92774  
 92775  /-! ## A — a região de Poincaré e a ação afim -/
 92776  
 92777  /-- a região: base = ponto do espaço-tempo ℝ⁴; profundidade = isotonia. -/
 92778  abbrev PoinRegion : Type := (Fin 4 → ℝ) × ℕ
 92779  
 92780  /-- a ordem: mesma base; cauda mais funda ⊆ mais rasa. -/
 92781  def poinLe (O₁ O₂ : PoinRegion) : Prop := O₁.1 = O₂.1 ∧ O₂.2 ≤ O₁.2
 92782  
 92783  /-- as fibras: as caudas ∞-dim do v106. -/
 92784  abbrev poinFiber (O : PoinRegion) : Type := tailSub O.2
 92785  
 92786  /-- a ação nas regiões: Poincaré age na base, preserva a profundidade. -/
 92787  def poinAct (g : PoincareGroup) (O : PoinRegion) : PoinRegion :=
 92788    (pAct g O.1, O.2)
 92789  
 92790  theorem poinAct_one (O : PoinRegion) : poinAct 1 O = O := by
 92791    unfold poinAct
 92792    rw [pAct_one]
 92793  
 92794  theorem poinAct_mul (g h : PoincareGroup) (O : PoinRegion) :
 92795      poinAct (g * h) O = poinAct g (poinAct h O) := by
 92796    unfold poinAct
 92797    rw [pAct_mul]
 92798  
 92799  theorem poinAct_mono (g : PoincareGroup) {O₁ O₂ : PoinRegion}
 92800      (h : poinLe O₁ O₂) : poinLe (poinAct g O₁) (poinAct g O₂) :=
 92801    ⟨by unfold poinAct; rw [h.1], h.2⟩
 92802  
 92803  /-! ## B — a rede de Poincaré (fibra = setor desconexo) -/
 92804  
 92805  /-- [KERNEL] ★★ A REDE DE POINCARÉ: as dez direções agem nas regiões;
 92806      a fibra representa o setor desconexo (paridade ⟹ flip). -/
 92807  @[reducible] def thePoincareNet :
 92808      PhysicalNetData PoinRegion poinLe poinFiber poinFiber where
 92809    net :=
 92810      { locks := fun O => tailLock O.2
 92811        internal := fun O s => lockFlow (tailLock O.2) (tailLock_selfadjoint O.2) s
 92812        internalW := fun O s =>
 92813          (lockFlow (tailLock O.2) (tailLock_selfadjoint O.2) s).toLinearIsometry
 92814        internal_intertwines := fun O s x =>
 92815          lockFlow_commutes (tailLock O.2) (tailLock_selfadjoint O.2) s x
 92816        G := PoincareGroup
 92817        act := poinAct
 92818        external := fun g O =>
 92819          if g.lor.1.det = 1 then LinearIsometryEquiv.refl ℂ _
 92820          else tailFlip O.2
 92821        externalW := fun g O =>
 92822          if g.lor.1.det = 1 then
 92823            (LinearIsometryEquiv.refl ℂ _).toLinearIsometry
 92824          else (tailFlip O.2).toLinearIsometry
 92825        external_intertwines := fun g O x => by
 92826          by_cases hdet : g.lor.1.det = 1
 92827          · simp only [hdet, if_pos]
 92828            rfl
 92829          · simp only [hdet, if_neg, not_false_iff]
 92830            exact Subtype.ext (by
 92831              show eraseFirst (theFlip (x : ellTwo))
 92832                = theFlip (eraseFirst (x : ellTwo))
 92833              calc eraseFirst (theFlip (x : ellTwo))
 92834                  = (eraseFirst * theFlip) (x : ellTwo) := rfl
 92835                _ = (theFlip * eraseFirst) (x : ellTwo) := by
 92836                    rw [theFlip_comm_eraseFirst]
 92837                _ = theFlip (eraseFirst (x : ellTwo)) := rfl)
 92838        incl := fun h => tailIncl h.2
 92839        inclW := fun h => tailIncl h.2
 92840        incl_intertwines := fun _ x => Subtype.ext rfl }
 92841    genuinely_isotone :=
 92842      ⟨((fun _ => 0 : Fin 4 → ℝ), 1), ((fun _ => 0 : Fin 4 → ℝ), 0),
 92843        ⟨rfl, Nat.zero_le 1⟩, tailIncl_not_surjective⟩
 92844    external_nontrivial := by
 92845      show Nontrivial PoincareGroup
 92846      refine ⟨⟨⟨(fun _ => 1 : Fin 4 → ℝ), 1⟩, 1, fun h => ?_⟩⟩
 92847      have htr := congrArg PoincareGroup.tr h
 92848      have h0 := congrArg (fun v : Fin 4 → ℝ => v 0) htr
 92849      simp only [poincare_one_tr] at h0
 92850      norm_num at h0
 92851  
 92852  /-! ## C — o certificado forte e A TESTEMUNHA -/
 92853  
 92854  /-- o certificado forte sobre a rede de Poincaré. -/
 92855  @[reducible] def thePoincareStrong : QGClosureCertificateStrong where
 92856    Region := PoinRegion
 92857    leR := poinLe
 92858    H := poinFiber
 92859    W := poinFiber
 92860    core := thePoincareNet
 92861    core_infinite := ⟨((fun _ => 0 : Fin 4 → ℝ), 0), tailSub_not_finiteDimensional 0⟩
 92862    ℍ := ellTwo
 92863    dirac := theGenuineDirac
 92864    home_infinite := ellTwo_not_finiteDimensional
 92865    corner_pos := genuineDirac_corner_pos
 92866    corner_finite := genuineDirac_corner_finite
 92867    frame := theCurvedFrame
 92868    frame_nonconstant := curvedFrame_nonconstant
 92869  
 92870  /-- [KERNEL] ★★★ A TESTEMUNHA DE POINCARÉ: FullWitnessData com o GRUPO
 92871      DE POINCARÉ genuíno (as dez direções) — sob nome NÃO-reservado
 92872      (o V2 segue reservado: falta a rep unitária fiel do setor conexo
 92873      e o fator III₁). -/
 92874  def thePoincareWitness : FullWitnessData where
 92875    toQGClosureCertificateStrong := thePoincareStrong
 92876    act_one := fun O => poinAct_one O
 92877    act_mul := fun g h O => poinAct_mul g h O
 92878    act_mono := fun g {O₁ O₂} h => poinAct_mono g h
 92879    geometric_nontrivial := by
 92880      dsimp only [thePoincareStrong, thePoincareNet]
 92881      refine ⟨⟨(fun _ => 1 : Fin 4 → ℝ), 1⟩,
 92882        ((fun _ => 0 : Fin 4 → ℝ), 0), fun h => ?_⟩
 92883      have hfst := congrArg Prod.fst h
 92884      have h0 := congrArg (fun v : Fin 4 → ℝ => v 0) hfst
 92885      unfold poinAct pAct at h0
 92886      simp only [lorentzGrp_one_val, Matrix.one_mulVec] at h0
 92887      norm_num at h0
 92888    flow_law := fun O s t x =>
 92889      lockFlow_add (tailLock O.2) (tailLock_selfadjoint O.2) s t x
 92890    covariant_inclusions := fun g {O₁ O₂} hle x => by
 92891      by_cases hdet : g.lor.1.det = 1
 92892      · dsimp only [thePoincareStrong, thePoincareNet]
 92893        simp only [hdet, if_pos]
 92894        exact Subtype.ext rfl
 92895      · dsimp only [thePoincareStrong, thePoincareNet]
 92896        simp only [hdet, if_neg, not_false_iff]
 92897        exact Subtype.ext rfl
 92898  
 92899  /-! ## D — os teoremas: a fibra sente, o boost move, ninguém é cego -/
 92900  
 92901  /-- o elemento de paridade em Poincaré: (0, P). -/
 92902  def parityElement : PoincareGroup := ⟨0, theParity⟩
 92903  
 92904  /-- [KERNEL] ★ a paridade FIXA a região da origem. -/
 92905  theorem parity_fixes_origin :
 92906      poinAct parityElement ((0 : Fin 4 → ℝ), (0 : ℕ))
 92907        = ((0 : Fin 4 → ℝ), (0 : ℕ)) := by
 92908    unfold poinAct pAct parityElement
 92909    rw [Matrix.mulVec_zero]
 92910    simp
 92911  
 92912  /-- [KERNEL] ★★ A FIBRA SENTE POINCARÉ: a paridade (0, P) — det = −1,
 92913      o setor desconexo — fixa a região da origem e MOVE a fibra
 92914      (flip e₀ = −e₀ ≠ e₀). O v114 tinha o flip de brinquedo; agora é o
 92915      grupo REAL. -/
 92916  theorem poincare_witness_fiber_sensitive :
 92917      thePoincareNet.net.external parityElement
 92918          ((fun _ => 0 : Fin 4 → ℝ), (0 : ℕ)) e0tail ≠ e0tail := by
 92919    dsimp only [thePoincareNet]
 92920    have hne : parityElement.lor.1.det ≠ 1 := by
 92921      unfold parityElement
 92922      rw [parity_det]
 92923      norm_num
 92924    simp only [hne, if_neg, not_false_iff]
 92925    intro h
 92926    have hcoe := congrArg Subtype.val h
 92927    have hflip : theFlip (firstInscription : ellTwo) = -firstInscription := by
 92928      have hP : firstAtom.starProjection (firstInscription : ellTwo)
 92929          = firstInscription :=
 92930        Submodule.starProjection_eq_self_iff.mpr
 92931          (Submodule.mem_span_singleton_self _)
 92932      show (firstInscription : ellTwo) - firstAtom.starProjection firstInscription
 92933          - firstAtom.starProjection firstInscription = -firstInscription
 92934      rw [hP]
 92935      abel
 92936    have h2 : (-firstInscription : ellTwo) = firstInscription := by
 92937      calc (-firstInscription : ellTwo)
 92938          = theFlip firstInscription := hflip.symm
 92939        _ = firstInscription := hcoe
 92940    have h3 : (firstInscription : ellTwo) + firstInscription = 0 := by
 92941      nth_rewrite 2 [← h2]
 92942      simp
 92943    have h4 : (firstInscription : ellTwo) = 0 := by
 92944      have h5 : (2 : ℂ) • (firstInscription : ellTwo) = 0 := by
 92945        rw [two_smul]
 92946        exact h3
 92947      have h6 := congrArg (fun y => (2 : ℂ)⁻¹ • y) h5
 92948      simpa [smul_smul] using h6
 92949    exact (inscriptions_orthonormal.ne_zero 0) h4
 92950  
 92951  /-- [KERNEL] ★★ O BOOST MOVE AS REGIÕES: χ ≠ 0 ⟹ (0, B(χ)) desloca a
 92952      região baseada em e₀ (a entrada sinh χ da coluna 0 não é nula). -/
 92953  theorem poincare_witness_boost_moves (χ : ℝ) (hχ : χ ≠ 0) :
 92954      poinAct ⟨0, theBoost χ⟩ ((Pi.single (0 : Fin 4) 1 : Fin 4 → ℝ), (0 : ℕ))
 92955        ≠ ((Pi.single (0 : Fin 4) 1 : Fin 4 → ℝ), (0 : ℕ)) := by
 92956    intro h
 92957    have hfst := congrArg Prod.fst h
 92958    unfold poinAct pAct at hfst
 92959    have h1 := congrArg (fun v : Fin 4 → ℝ => v 1) hfst
 92960    simp only [Pi.add_apply] at h1
 92961    have hmv : (theBoost χ).1.mulVec (Pi.single (0 : Fin 4) 1)
 92962        = fun i => (theBoost χ).1 i 0 := by
 92963      rw [Matrix.mulVec_single_one]
 92964      rfl
 92965    rw [hmv] at h1
 92966    have hb10 : (theBoost χ).1 1 0 = Real.sinh χ := by
 92967      show boostMat χ 1 0 = Real.sinh χ
 92968      unfold boostMat
 92969      simp
 92970    have hs0 : (Pi.single (0 : Fin 4) 1 : Fin 4 → ℝ) 1 = 0 := by
 92971      rw [Pi.single_eq_of_ne]
 92972      decide
 92973    simp only [hb10, hs0, Pi.zero_apply, add_zero] at h1
 92974    exact (Real.sinh_ne_zero.mpr hχ) h1
 92975  
 92976  /-- [KERNEL] ★★ NENHUMA DIREÇÃO É CEGA: quem fixa TODAS as regiões da
 92977      rede é a identidade de Poincaré (a fidelidade desce à rede). -/
 92978  theorem poincare_witness_faithful (g : PoincareGroup)
 92979      (h : ∀ O : PoinRegion, poinAct g O = O) : g = 1 := by
 92980    apply poincare_faithful
 92981    intro x
 92982    have hx := h (x, 0)
 92983    have hfst := congrArg Prod.fst hx
 92984    exact hfst
 92985  
 92986  /-- [KERNEL] ★ HONESTIDADE COMO TEOREMA: o setor PRÓPRIO (det = 1) age
 92987      trivialmente nas fibras — a rep fibrada deste habitante fatora pela
 92988      paridade; a rep unitária FIEL do setor conexo (∞-dim, sem versão
 92989      f.d.) + III₁ = o resíduo NOMEADO do V2 reservado. -/
 92990  theorem proper_sector_fibers_blind (g : PoincareGroup)
 92991      (hdet : g.lor.1.det = 1) (O : PoinRegion) :
 92992      thePoincareNet.net.external g O = LinearIsometryEquiv.refl ℂ _ := by
 92993    dsimp only [thePoincareNet]
 92994    simp only [hdet, if_pos]
 92995  
 92996  end
 92997  
 92998  end TGLExt
 92999  ''',
 93000      "TGLExt/RegularRep.lean":
 93001  r'''import TGLExt.PoincareWitness
 93002  
 93003  set_option autoImplicit false
 93004  set_option linter.unusedSectionVars false
 93005  set_option maxHeartbeats 1000000
 93006  
 93007  /-!
 93008  # A REPRESENTAÇÃO FIEL: Poincaré inteiro age unitariamente em L²(ℝ⁴)
 93009    [TGLExt — v118, o incremento 39 do programa SemifiniteAnalysis]
 93010  
 93011  O v116 nomeou o resíduo da testemunha: "rep unitária FIEL do setor
 93012  conexo (∞-dim; não existe f.d.) + III₁". Esta pedra CONSTRÓI a metade
 93013  construtível — a representação regular:
 93014  
 93015  * `SpacetimeL2` = L²(ℝ⁴, ℂ) com a medida de Lebesgue — ∞-dim;
 93016  * ★★ `measurePreserving_pAct` — TODA transformação de Poincaré preserva
 93017    a medida de Lebesgue (|det Λ| = 1 pela relação definidora + translação
 93018    invariante): a unitariedade nasce da relação ΛᵀηΛ = η;
 93019  * ★★ `regularRep` — U(g)F = F ∘ φ(g⁻¹): isometria linear de L², com
 93020    ★ `regularRep_one` (U(1) = id) e ★★ `regularRep_mul`
 93021    (U(g)U(h) = U(gh) — a lei de grupo);
 93022  * ★★★ `regularRep_faithful` — A FIDELIDADE: para TODO g ≠ 1 existe
 93023    F ∈ L² com U(g)F ≠ F (o indicador de uma bola pequena em torno de um
 93024    ponto movido — o deslocamento é visto por um conjunto de medida
 93025    positiva). NENHUMA direção é cega: translações, rotações, PARIDADE e
 93026    BOOSTS movem vetores de L²;
 93027  * ★★ `regularRep_moves_boost` — o corolário nomeado: o BOOST (χ ≠ 0),
 93028    que a fibra do v116 não via (setor próprio cego), MOVE vetores da
 93029    representação regular.
 93030  
 93031  O QUE ISTO FECHA: a metade "rep unitária fiel em ∞-dim" do resíduo da
 93032  witness EXISTE em kernel. O QUE SEGUE ABERTO (nomeado, sem véu): acoplar
 93033  esta representação às FIBRAS da rede covariante e o fator III₁ (teoria
 93034  modular de von Neumann, ausente da mathlib) — o `qgClosureCertificateV2`
 93035  segue RESERVADO (lição v103, oitava aplicação).
 93036  
 93037  β jamais literal. Sem sorry, sem axiom.
 93038  -/
 93039  
 93040  namespace TGLExt
 93041  
 93042  open MeasureTheory Metric
 93043  
 93044  noncomputable section
 93045  
 93046  /-- L²(ℝ⁴, ℂ): a morada da representação regular. -/
 93047  abbrev SpacetimeL2 : Type := Lp ℂ 2 (volume : Measure (Fin 4 → ℝ))
 93048  
 93049  /-! ## A — Poincaré preserva Lebesgue -/
 93050  
 93051  theorem lorentz_det_ne_zero (Λ : LorentzGrp) : Λ.1.det ≠ 0 := by
 93052    intro h
 93053    have h2 := lorentz_det_sq Λ
 93054    rw [h] at h2
 93055    norm_num at h2
 93056  
 93057  theorem lorentz_abs_det_inv_one (Λ : LorentzGrp) : |(Λ.1.det)⁻¹| = 1 := by
 93058    have h2 := lorentz_det_sq Λ
 93059    have habs : |Λ.1.det| = 1 := by
 93060      nlinarith [abs_nonneg Λ.1.det, sq_abs Λ.1.det,
 93061        sq_nonneg (|Λ.1.det| - 1), sq_nonneg (|Λ.1.det| + 1)]
 93062    rw [abs_inv, habs]
 93063    norm_num
 93064  
 93065  /-- [KERNEL] ★ a parte de Lorentz preserva Lebesgue (|det| = 1). -/
 93066  theorem measurePreserving_mulVec (Λ : LorentzGrp) :
 93067      MeasurePreserving (fun x : Fin 4 → ℝ => Λ.1.mulVec x) volume volume := by
 93068    have hfun : (fun x : Fin 4 → ℝ => Λ.1.mulVec x) = Matrix.toLin' Λ.1 := by
 93069      funext x
 93070      rw [Matrix.toLin'_apply]
 93071    rw [hfun]
 93072    refine ⟨(LinearMap.continuous_on_pi _).measurable, ?_⟩
 93073    rw [Real.map_matrix_volume_pi_eq_smul_volume_pi (lorentz_det_ne_zero Λ),
 93074      lorentz_abs_det_inv_one, ENNReal.ofReal_one, one_smul]
 93075  
 93076  /-- [KERNEL] ★ a translação preserva Lebesgue (invariância de Haar). -/
 93077  theorem measurePreserving_translate (a : Fin 4 → ℝ) :
 93078      MeasurePreserving (fun x : Fin 4 → ℝ => x + a) volume volume :=
 93079    ⟨measurable_add_const a, map_add_right_eq_self volume a⟩
 93080  
 93081  /-- [KERNEL] ★★ TODA transformação de Poincaré preserva a medida de
 93082      Lebesgue: a unitariedade nasce de ΛᵀηΛ = η (|det Λ| = 1). -/
 93083  theorem measurePreserving_pAct (g : PoincareGroup) :
 93084      MeasurePreserving (pAct g) volume volume := by
 93085    have hfun : pAct g
 93086        = (fun x : Fin 4 → ℝ => x + g.tr)
 93087          ∘ (fun x : Fin 4 → ℝ => g.lor.1.mulVec x) := by
 93088      funext x
 93089      rfl
 93090    rw [hfun]
 93091    exact (measurePreserving_translate g.tr).comp (measurePreserving_mulVec g.lor)
 93092  
 93093  /-! ## B — a representação regular -/
 93094  
 93095  /-- A REPRESENTAÇÃO REGULAR: U(g)F = F ∘ φ(g⁻¹). -/
 93096  def regularRep (g : PoincareGroup) : SpacetimeL2 →ₗᵢ[ℂ] SpacetimeL2 :=
 93097    Lp.compMeasurePreservingₗᵢ ℂ (pAct g⁻¹) (measurePreserving_pAct g⁻¹)
 93098  
 93099  theorem regularRep_apply (g : PoincareGroup) (F : SpacetimeL2) :
 93100      regularRep g F
 93101        = Lp.compMeasurePreserving (pAct g⁻¹) (measurePreserving_pAct g⁻¹) F := rfl
 93102  
 93103  /-- a congruência da composição (a prova é irrelevante, a função manda). -/
 93104  theorem comp_congr_fun {f₁ f₂ : (Fin 4 → ℝ) → (Fin 4 → ℝ)} (h : f₁ = f₂)
 93105      (hf₁ : MeasurePreserving f₁ (volume : Measure (Fin 4 → ℝ)) volume)
 93106      (F : SpacetimeL2) :
 93107      Lp.compMeasurePreserving f₁ hf₁ F
 93108        = Lp.compMeasurePreserving f₂ (h ▸ hf₁) F := by
 93109    subst h
 93110    rfl
 93111  
 93112  /-- [KERNEL] ★ U(1) = id. -/
 93113  theorem regularRep_one (F : SpacetimeL2) : regularRep 1 F = F := by
 93114    rw [regularRep_apply]
 93115    have h1 : pAct (1 : PoincareGroup)⁻¹ = id := by
 93116      funext x
 93117      rw [inv_one, pAct_one]
 93118      rfl
 93119    rw [comp_congr_fun h1 (measurePreserving_pAct 1⁻¹) F]
 93120    exact Lp.compMeasurePreserving_id_apply F
 93121  
 93122  /-- [KERNEL] ★★ A LEI DE GRUPO: U(gh) = U(g) ∘ U(h). -/
 93123  theorem regularRep_mul (g h : PoincareGroup) (F : SpacetimeL2) :
 93124      regularRep (g * h) F = regularRep g (regularRep h F) := by
 93125    rw [regularRep_apply, regularRep_apply, regularRep_apply]
 93126    have hfun : pAct ((g * h)⁻¹) = pAct h⁻¹ ∘ pAct g⁻¹ := by
 93127      funext x
 93128      rw [mul_inv_rev]
 93129      exact pAct_mul h⁻¹ g⁻¹ x
 93130    rw [comp_congr_fun hfun (measurePreserving_pAct (g * h)⁻¹) F]
 93131    exact Lp.compMeasurePreserving_comp_apply F
 93132      (measurePreserving_pAct h⁻¹) (measurePreserving_pAct g⁻¹)
 93133  
 93134  /-! ## C — A FIDELIDADE: nenhuma direção é cega em L² -/
 93135  
 93136  /-- o indicador de uma bola como elemento de L². -/
 93137  def ballIndicator (x₀ : Fin 4 → ℝ) (r : ℝ) : SpacetimeL2 :=
 93138    indicatorConstLp 2
 93139      (measurableSet_ball : MeasurableSet (Metric.ball x₀ r))
 93140      (ne_of_lt (measure_ball_lt_top : volume (Metric.ball x₀ r) < ⊤)) (1 : ℂ)
 93141  
 93142  theorem ballIndicator_coe (x₀ : Fin 4 → ℝ) (r : ℝ) :
 93143      ballIndicator x₀ r
 93144        =ᵐ[volume] (Metric.ball x₀ r).indicator (fun _ => (1 : ℂ)) := by
 93145    unfold ballIndicator
 93146    exact indicatorConstLp_coeFn
 93147  
 93148  /-- [KERNEL] ★★★ A FIDELIDADE DA REPRESENTAÇÃO REGULAR: todo g ≠ 1 move
 93149      algum vetor de L² — o indicador de uma bola pequena em torno de um
 93150      ponto que g⁻¹ desloca. Translações, rotações, paridade E BOOSTS:
 93151      nenhuma das dez direções é cega na representação regular. -/
 93152  theorem regularRep_faithful (g : PoincareGroup) (hg : g ≠ 1) :
 93153      ∃ F : SpacetimeL2, regularRep g F ≠ F := by
 93154    -- (1) um ponto movido por φ := pAct g⁻¹
 93155    have hginv : g⁻¹ ≠ 1 := fun h => hg (by
 93156      have := congrArg (·⁻¹) h
 93157      simpa using this)
 93158    have hmoved : ∃ x₀, pAct g⁻¹ x₀ ≠ x₀ := by
 93159      by_contra hall
 93160      push Not at hall
 93161      exact hginv (poincare_faithful g⁻¹ hall)
 93162    obtain ⟨x₀, hx₀⟩ := hmoved
 93163    set φ := pAct g⁻¹ with hφdef
 93164    set y₀ := φ x₀ with hy₀
 93165    have hd : 0 < dist y₀ x₀ := dist_pos.mpr hx₀
 93166    set r := dist y₀ x₀ / 3 with hr
 93167    have hrpos : 0 < r := by positivity
 93168    -- (2) a constante de Lipschitz da parte linear
 93169    set L := LinearMap.toContinuousLinearMap (Matrix.toLin' (g⁻¹).lor.1) with hL
 93170    have hlip : ∀ x, dist (φ x) y₀ ≤ ‖L‖ * dist x x₀ := by
 93171      intro x
 93172      have hsub : φ x - y₀ = L (x - x₀) := by
 93173        show pAct g⁻¹ x - pAct g⁻¹ x₀ = L (x - x₀)
 93174        unfold pAct
 93175        have : L (x - x₀) = (g⁻¹).lor.1.mulVec (x - x₀) := by
 93176          show Matrix.toLin' (g⁻¹).lor.1 (x - x₀) = _
 93177          rw [Matrix.toLin'_apply]
 93178        rw [this, Matrix.mulVec_sub]
 93179        abel
 93180      rw [dist_eq_norm, hsub]
 93181      calc ‖L (x - x₀)‖ ≤ ‖L‖ * ‖x - x₀‖ := L.le_opNorm _
 93182        _ = ‖L‖ * dist x x₀ := by rw [dist_eq_norm]
 93183    -- (3) o raio pequeno: dentro de B(x₀, δ) o φ manda tudo perto de y₀
 93184    set δ := min r (r / (‖L‖ + 1)) with hδ
 93185    have hδpos : 0 < δ := by
 93186      apply lt_min hrpos
 93187      positivity
 93188    have hδr : δ ≤ r := min_le_left _ _
 93189    have hnorm_pos : (0 : ℝ) < ‖L‖ + 1 := by positivity
 93190    have himage : ∀ x ∈ Metric.ball x₀ δ, dist (φ x) y₀ < r := by
 93191      intro x hx
 93192      have hdx : dist x x₀ < δ := mem_ball.mp hx
 93193      calc dist (φ x) y₀ ≤ ‖L‖ * dist x x₀ := hlip x
 93194        _ ≤ ‖L‖ * δ := by
 93195            apply mul_le_mul_of_nonneg_left (le_of_lt hdx) (norm_nonneg _)
 93196        _ ≤ ‖L‖ * (r / (‖L‖ + 1)) := by
 93197            apply mul_le_mul_of_nonneg_left (min_le_right _ _) (norm_nonneg _)
 93198        _ < r := by
 93199            rw [div_eq_mul_inv]
 93200            rw [← mul_assoc]
 93201            have h1 : ‖L‖ * r < (‖L‖ + 1) * r := by nlinarith [hrpos]
 93202            calc ‖L‖ * r * (‖L‖ + 1)⁻¹ < (‖L‖ + 1) * r * (‖L‖ + 1)⁻¹ := by
 93203                  apply mul_lt_mul_of_pos_right h1
 93204                  positivity
 93205              _ = r := by field_simp
 93206    -- (4) dentro de B(x₀, δ): o indicador vale 1 e o transportado vale 0
 93207    set F := ballIndicator x₀ r with hF
 93208    refine ⟨F, fun heq => ?_⟩
 93209    -- as duas classes têm representantes explícitos
 93210    have hUF : regularRep g F =ᵐ[volume] fun x => (F : (Fin 4 → ℝ) → ℂ) (φ x) := by
 93211      rw [regularRep_apply]
 93212      exact Lp.coeFn_compMeasurePreserving F (measurePreserving_pAct g⁻¹)
 93213    have hcoe : (F : (Fin 4 → ℝ) → ℂ)
 93214        =ᵐ[volume] (Metric.ball x₀ r).indicator (fun _ => (1 : ℂ)) :=
 93215      ballIndicator_coe x₀ r
 93216    have hmap : (volume : Measure (Fin 4 → ℝ)).map φ = volume :=
 93217      (measurePreserving_pAct g⁻¹).map_eq
 93218    have hcomp : (fun x => (F : (Fin 4 → ℝ) → ℂ) (φ x))
 93219        =ᵐ[volume] fun x => (Metric.ball x₀ r).indicator (fun _ => (1 : ℂ)) (φ x) := by
 93220      have h1 : ((F : (Fin 4 → ℝ) → ℂ) ∘ φ)
 93221          =ᵐ[volume] ((Metric.ball x₀ r).indicator (fun _ => (1 : ℂ)) ∘ φ) := by
 93222        apply ae_eq_comp ((measurePreserving_pAct g⁻¹).measurable.aemeasurable)
 93223        rw [hmap]
 93224        exact hcoe
 93225      exact h1
 93226    -- a igualdade em Lp forçaria indicator∘φ =ᵃᵉ indicator
 93227    have hae : (fun x => (Metric.ball x₀ r).indicator (fun _ => (1 : ℂ)) (φ x))
 93228        =ᵐ[volume] (Metric.ball x₀ r).indicator (fun _ => (1 : ℂ)) := by
 93229      calc (fun x => (Metric.ball x₀ r).indicator (fun _ => (1 : ℂ)) (φ x))
 93230          =ᵐ[volume] (fun x => (F : (Fin 4 → ℝ) → ℂ) (φ x)) := hcomp.symm
 93231        _ =ᵐ[volume] regularRep g F := hUF.symm
 93232        _ =ᵐ[volume] (F : (Fin 4 → ℝ) → ℂ) := by rw [heq]
 93233        _ =ᵐ[volume] (Metric.ball x₀ r).indicator (fun _ => (1 : ℂ)) := hcoe
 93234    -- mas as duas funções diferem em TODA a bola B(x₀, δ), de medida positiva
 93235    have hdiff : Metric.ball x₀ δ
 93236        ⊆ {x | (Metric.ball x₀ r).indicator (fun _ => (1 : ℂ)) (φ x)
 93237               ≠ (Metric.ball x₀ r).indicator (fun _ => (1 : ℂ)) x} := by
 93238      intro x hx
 93239      have hin : x ∈ Metric.ball x₀ r :=
 93240        mem_ball.mpr (lt_of_lt_of_le (mem_ball.mp hx) hδr)
 93241      have hout : φ x ∉ Metric.ball x₀ r := by
 93242        intro hmem
 93243        have h1 : dist (φ x) y₀ < r := himage x hx
 93244        have h2 : dist (φ x) x₀ < r := mem_ball.mp hmem
 93245        have h3 : dist y₀ x₀ ≤ dist y₀ (φ x) + dist (φ x) x₀ := dist_triangle _ _ _
 93246        rw [dist_comm y₀ (φ x)] at h3
 93247        have : dist y₀ x₀ < 2 * r := by linarith
 93248        rw [hr] at this
 93249        linarith [hd]
 93250      show (Metric.ball x₀ r).indicator (fun _ => (1 : ℂ)) (φ x)
 93251          ≠ (Metric.ball x₀ r).indicator (fun _ => (1 : ℂ)) x
 93252      rw [Set.indicator_of_notMem hout, Set.indicator_of_mem hin]
 93253      norm_num
 93254    have hnull : volume {x | (Metric.ball x₀ r).indicator (fun _ => (1 : ℂ)) (φ x)
 93255        ≠ (Metric.ball x₀ r).indicator (fun _ => (1 : ℂ)) x} = 0 := by
 93256      exact hae
 93257    have hpos : (0 : ENNReal) < volume (Metric.ball x₀ δ) :=
 93258      measure_ball_pos volume x₀ hδpos
 93259    have : volume (Metric.ball x₀ δ) = 0 :=
 93260      le_antisymm (hnull ▸ measure_mono hdiff) zero_le
 93261    rw [this] at hpos
 93262    exact lt_irrefl 0 hpos
 93263  
 93264  /-- o boost puro como elemento de Poincaré. -/
 93265  def boostElement (χ : ℝ) : PoincareGroup := ⟨0, theBoost χ⟩
 93266  
 93267  theorem boostElement_ne_one (χ : ℝ) (hχ : χ ≠ 0) : boostElement χ ≠ 1 := by
 93268    intro h
 93269    have hlor := congrArg PoincareGroup.lor h
 93270    exact boost_ne_one χ hχ (by
 93271      show theBoost χ = 1
 93272      exact hlor)
 93273  
 93274  /-- [KERNEL] ★★ O SETOR QUE ERA CEGO AGORA É VISTO: o boost (χ ≠ 0)
 93275      MOVE vetores de L² — a direção que a fibra do v116 não via
 93276      (`proper_sector_fibers_blind`) age NÃO-trivialmente na
 93277      representação regular. -/
 93278  theorem regularRep_moves_boost (χ : ℝ) (hχ : χ ≠ 0) :
 93279      ∃ F : SpacetimeL2, regularRep (boostElement χ) F ≠ F :=
 93280    regularRep_faithful (boostElement χ) (boostElement_ne_one χ hχ)
 93281  
 93282  /-- [KERNEL] ★ a morada é genuinamente ∞-dimensional (herda o padrão do
 93283      programa: L² sobre um espaço sem átomos não é finito-dim; aqui basta
 93284      o não-trivial: a bola unitária tem indicador não-nulo). -/
 93285  theorem spacetimeL2_nontrivial : ∃ F : SpacetimeL2, F ≠ 0 := by
 93286    refine ⟨ballIndicator 0 1, fun h => ?_⟩
 93287    have hcoe := ballIndicator_coe (0 : Fin 4 → ℝ) 1
 93288    rw [h] at hcoe
 93289    have hzero : ((0 : SpacetimeL2) : (Fin 4 → ℝ) → ℂ) =ᵐ[volume] 0 :=
 93290      Lp.coeFn_zero ℂ 2 volume
 93291    have hae : (Metric.ball (0 : Fin 4 → ℝ) 1).indicator (fun _ => (1 : ℂ))
 93292        =ᵐ[volume] 0 := (hcoe.symm.trans hzero)
 93293    have hdiff : Metric.ball (0 : Fin 4 → ℝ) 1
 93294        ⊆ {x | (Metric.ball (0 : Fin 4 → ℝ) 1).indicator (fun _ => (1 : ℂ)) x
 93295               ≠ (0 : (Fin 4 → ℝ) → ℂ) x} := by
 93296      intro x hx
 93297      show (Metric.ball (0 : Fin 4 → ℝ) 1).indicator (fun _ => (1 : ℂ)) x ≠ 0
 93298      rw [Set.indicator_of_mem hx]
 93299      norm_num
 93300    have hnull : volume {x | (Metric.ball (0 : Fin 4 → ℝ) 1).indicator
 93301        (fun _ => (1 : ℂ)) x ≠ (0 : (Fin 4 → ℝ) → ℂ) x} = 0 := hae
 93302    have hpos : (0 : ENNReal) < volume (Metric.ball (0 : Fin 4 → ℝ) 1) :=
 93303      measure_ball_pos volume 0 one_pos
 93304    have : volume (Metric.ball (0 : Fin 4 → ℝ) 1) = 0 :=
 93305      le_antisymm (hnull ▸ measure_mono hdiff) zero_le
 93306    rw [this] at hpos
 93307    exact lt_irrefl 0 hpos
 93308  
 93309  end
 93310  
 93311  end TGLExt
 93312  ''',
 93313      "TGLExt/TracelessAlgebra.lean":
 93314  r'''import TGLExt.RegularRep
 93315  
 93316  set_option autoImplicit false
 93317  set_option linter.unusedSectionVars false
 93318  set_option maxHeartbeats 1000000
 93319  
 93320  /-!
 93321  # A PAREDE DE FUNDO, PRIMEIRO TIJOLO: "o único traço é zero" — em kernel
 93322    [TGLExt — v119, o incremento 40 do programa SemifiniteAnalysis]
 93323  
 93324  A última parede da testemunha é o fator III₁ — teoria modular de von
 93325  Neumann, ausente da mathlib. O mandato: "se tiver que ser feita à mão,
 93326  que seja feito." Esta pedra põe o primeiro tijolo:
 93327  
 93328  * ★★ `evenShift`/`oddShift` + retrações — A BIPARTIÇÃO DE ℓ²: quatro
 93329    operadores contínuos com cE·u = 1, cO·v = 1 e u·cE + v·cO = 1 (a casa
 93330    é isomorfa a DUAS cópias de si — a marca das álgebras infinitas), com
 93331    as três identidades PONTUAIS;
 93332  * `TracialState` — o contrato tipado do traço limitado (linear,
 93333    positivo-real, *-simétrico, tracial), com star = adjunto da C*-face;
 93334  * ★★ `tracial_one_eq_zero` — a bipartição mata φ(1) por traço puro:
 93335    φ(1) = φ(cE·u) = φ(u·cE), idem ímpar; somando, 2φ(1) = φ(1);
 93336  * ★★★ `tracial_state_is_zero` — O TEOREMA: TODO estado tracial sobre
 93337    B(ℓ²) é IDENTICAMENTE ZERO — "o único traço é zero" (a leitura do
 93338    operador, v117) no nível da ÁLGEBRA: o argumento quadrático da
 93339    positividade sobre φ(1) = 0;
 93340  * ★★ `fullAlgebra` — B(ℓ²) como ÁLGEBRA DE VON NEUMANN (o primeiro
 93341    objeto de von Neumann do programa) e a bipartição mora nela.
 93342  
 93343  HONESTIDADE (sem véu): B(ℓ²) é tipo I∞, não III — o que sobrevive nela
 93344  é o PESO semifinito Tr (não-limitado). Este teorema mata os traços
 93345  LIMITADOS (estados); a parede III₁ verdadeira = matar também o peso
 93346  semifinito normal. Dois mecanismos independentes agora em kernel: o
 93347  assassino de FLUXO (v45: τ∘θ_s = e^{−s}τ ⟹ τ = 0) e o assassino de
 93348  ÁLGEBRA (v119: a bipartição). O que falta para III₁: pesos, normalidade
 93349  e um fator concreto (Araki–Woods) — o programa, pedra a pedra.
 93350  
 93351  β jamais literal. Sem sorry, sem axiom.
 93352  -/
 93353  
 93354  namespace TGLExt
 93355  
 93356  open scoped ComplexConjugate ENNReal
 93357  
 93358  noncomputable section
 93359  
 93360  /-! ## A — as funções da bipartição -/
 93361  
 93362  /-- (u x)ₖ = x_{k/2} se k é par, 0 se ímpar. -/
 93363  def evenShiftFun (x : ℕ → ℂ) : ℕ → ℂ :=
 93364    fun k => if k % 2 = 0 then x (k / 2) else 0
 93365  
 93366  /-- (v x)ₖ = x_{k/2} se k é ímpar, 0 se par. -/
 93367  def oddShiftFun (x : ℕ → ℂ) : ℕ → ℂ :=
 93368    fun k => if k % 2 = 1 then x (k / 2) else 0
 93369  
 93370  /-- a retração par: (cE y)ₙ = y_{2n}. -/
 93371  def coEvenFun (y : ℕ → ℂ) : ℕ → ℂ := fun n => y (2 * n)
 93372  
 93373  /-- a retração ímpar: (cO y)ₙ = y_{2n+1}. -/
 93374  def coOddFun (y : ℕ → ℂ) : ℕ → ℂ := fun n => y (2 * n + 1)
 93375  
 93376  theorem evenShiftFun_double (x : ℕ → ℂ) (n : ℕ) :
 93377      evenShiftFun x (2 * n) = x n := by
 93378    unfold evenShiftFun
 93379    rw [if_pos (by omega : (2 * n) % 2 = 0)]
 93380    congr 1
 93381    omega
 93382  
 93383  theorem oddShiftFun_double (x : ℕ → ℂ) (n : ℕ) :
 93384      oddShiftFun x (2 * n + 1) = x n := by
 93385    unfold oddShiftFun
 93386    rw [if_pos (by omega : (2 * n + 1) % 2 = 1)]
 93387    congr 1
 93388    omega
 93389  
 93390  theorem double_injective : Function.Injective (fun n : ℕ => 2 * n) := by
 93391    intro a b h
 93392    simpa using h
 93393  
 93394  theorem double_succ_injective :
 93395      Function.Injective (fun n : ℕ => 2 * n + 1) := by
 93396    intro a b h
 93397    simpa using h
 93398  
 93399  theorem evenShiftFun_support (x : ℕ → ℂ) (k : ℕ)
 93400      (hk : k ∉ Set.range (fun n : ℕ => 2 * n)) :
 93401      ‖evenShiftFun x k‖ ^ (2 : ℝ≥0∞).toReal = 0 := by
 93402    have hodd : k % 2 = 1 := by
 93403      by_contra h
 93404      exact hk ⟨k / 2, show 2 * (k / 2) = k by omega⟩
 93405    unfold evenShiftFun
 93406    rw [if_neg (by omega)]
 93407    rw [norm_zero]
 93408    rw [Real.zero_rpow (by norm_num)]
 93409  
 93410  theorem oddShiftFun_support (x : ℕ → ℂ) (k : ℕ)
 93411      (hk : k ∉ Set.range (fun n : ℕ => 2 * n + 1)) :
 93412      ‖oddShiftFun x k‖ ^ (2 : ℝ≥0∞).toReal = 0 := by
 93413    have heven : k % 2 = 0 := by
 93414      by_contra h
 93415      exact hk ⟨k / 2, show 2 * (k / 2) + 1 = k by omega⟩
 93416    unfold oddShiftFun
 93417    rw [if_neg (by omega)]
 93418    rw [norm_zero]
 93419    rw [Real.zero_rpow (by norm_num)]
 93420  
 93421  /-! ## B — pertinência e limitação -/
 93422  
 93423  theorem evenShiftFun_support' (x : ℕ → ℂ) :
 93424      (Function.support fun k => ‖evenShiftFun x k‖ ^ (2 : ℝ≥0∞).toReal)
 93425        ⊆ Set.range (fun n : ℕ => 2 * n) := by
 93426    intro k hk
 93427    by_contra hr
 93428    exact hk (evenShiftFun_support x k hr)
 93429  
 93430  theorem oddShiftFun_support' (x : ℕ → ℂ) :
 93431      (Function.support fun k => ‖oddShiftFun x k‖ ^ (2 : ℝ≥0∞).toReal)
 93432        ⊆ Set.range (fun n : ℕ => 2 * n + 1) := by
 93433    intro k hk
 93434    by_contra hr
 93435    exact hk (oddShiftFun_support x k hr)
 93436  
 93437  theorem memℓp_two_iff_summable (f : ℕ → ℂ) :
 93438      Memℓp f 2 ↔ Summable (fun k => ‖f k‖ ^ (2 : ℝ≥0∞).toReal) := by
 93439    constructor
 93440    · intro h
 93441      exact h.summable (by norm_num)
 93442    · intro h
 93443      exact memℓp_gen h
 93444  
 93445  theorem evenShiftFun_memℓp (x : ellTwo) :
 93446      Memℓp (evenShiftFun (x : ℕ → ℂ)) 2 := by
 93447    rw [memℓp_two_iff_summable]
 93448    rw [← Function.Injective.summable_iff double_injective
 93449      (evenShiftFun_support (x : ℕ → ℂ))]
 93450    have hcong : ((fun k => ‖evenShiftFun (x : ℕ → ℂ) k‖ ^ (2 : ℝ≥0∞).toReal)
 93451        ∘ (fun n : ℕ => 2 * n))
 93452        = fun n => ‖(x : ℕ → ℂ) n‖ ^ (2 : ℝ≥0∞).toReal := by
 93453      funext n
 93454      show ‖evenShiftFun (x : ℕ → ℂ) (2 * n)‖ ^ (2 : ℝ≥0∞).toReal = _
 93455      rw [evenShiftFun_double]
 93456    rw [hcong]
 93457    exact (lp.memℓp x).summable (by norm_num)
 93458  
 93459  theorem oddShiftFun_memℓp (x : ellTwo) :
 93460      Memℓp (oddShiftFun (x : ℕ → ℂ)) 2 := by
 93461    rw [memℓp_two_iff_summable]
 93462    rw [← Function.Injective.summable_iff double_succ_injective
 93463      (oddShiftFun_support (x : ℕ → ℂ))]
 93464    have hcong : ((fun k => ‖oddShiftFun (x : ℕ → ℂ) k‖ ^ (2 : ℝ≥0∞).toReal)
 93465        ∘ (fun n : ℕ => 2 * n + 1))
 93466        = fun n => ‖(x : ℕ → ℂ) n‖ ^ (2 : ℝ≥0∞).toReal := by
 93467      funext n
 93468      show ‖oddShiftFun (x : ℕ → ℂ) (2 * n + 1)‖ ^ (2 : ℝ≥0∞).toReal = _
 93469      rw [oddShiftFun_double]
 93470    rw [hcong]
 93471    exact (lp.memℓp x).summable (by norm_num)
 93472  
 93473  theorem coEvenFun_memℓp (y : ellTwo) :
 93474      Memℓp (coEvenFun (y : ℕ → ℂ)) 2 := by
 93475    rw [memℓp_two_iff_summable]
 93476    have hy : Summable (fun k => ‖(y : ℕ → ℂ) k‖ ^ (2 : ℝ≥0∞).toReal) :=
 93477      (lp.memℓp y).summable (by norm_num)
 93478    refine summable_of_sum_range_le
 93479      (c := ∑' k, ‖(y : ℕ → ℂ) k‖ ^ (2 : ℝ≥0∞).toReal) ?_ ?_
 93480    · intro n
 93481      positivity
 93482    · intro N
 93483      have himg : ∑ n ∈ Finset.range N,
 93484          ‖coEvenFun (y : ℕ → ℂ) n‖ ^ (2 : ℝ≥0∞).toReal
 93485          = ∑ k ∈ (Finset.range N).image (fun n => 2 * n),
 93486              ‖(y : ℕ → ℂ) k‖ ^ (2 : ℝ≥0∞).toReal := by
 93487        rw [Finset.sum_image (fun a _ b _ h => double_injective h)]
 93488        rfl
 93489      rw [himg]
 93490      exact Summable.sum_le_tsum _ (fun k _ => by positivity) hy
 93491  
 93492  theorem coOddFun_memℓp (y : ellTwo) :
 93493      Memℓp (coOddFun (y : ℕ → ℂ)) 2 := by
 93494    rw [memℓp_two_iff_summable]
 93495    have hy : Summable (fun k => ‖(y : ℕ → ℂ) k‖ ^ (2 : ℝ≥0∞).toReal) :=
 93496      (lp.memℓp y).summable (by norm_num)
 93497    refine summable_of_sum_range_le
 93498      (c := ∑' k, ‖(y : ℕ → ℂ) k‖ ^ (2 : ℝ≥0∞).toReal) ?_ ?_
 93499    · intro n
 93500      positivity
 93501    · intro N
 93502      have himg : ∑ n ∈ Finset.range N,
 93503          ‖coOddFun (y : ℕ → ℂ) n‖ ^ (2 : ℝ≥0∞).toReal
 93504          = ∑ k ∈ (Finset.range N).image (fun n => 2 * n + 1),
 93505              ‖(y : ℕ → ℂ) k‖ ^ (2 : ℝ≥0∞).toReal := by
 93506        rw [Finset.sum_image (fun a _ b _ h => double_succ_injective h)]
 93507        rfl
 93508      rw [himg]
 93509      exact Summable.sum_le_tsum _ (fun k _ => by positivity) hy
 93510  
 93511  /-! ## C — os quatro operadores contínuos -/
 93512  
 93513  def evenShiftLM : ellTwo →ₗ[ℂ] ellTwo where
 93514    toFun x := ⟨evenShiftFun (x : ℕ → ℂ), evenShiftFun_memℓp x⟩
 93515    map_add' x y := by
 93516      apply Subtype.ext
 93517      funext k
 93518      show evenShiftFun ((x : ℕ → ℂ) + (y : ℕ → ℂ)) k
 93519          = evenShiftFun (x : ℕ → ℂ) k + evenShiftFun (y : ℕ → ℂ) k
 93520      unfold evenShiftFun
 93521      by_cases h : k % 2 = 0 <;> simp [h]
 93522    map_smul' c x := by
 93523      apply Subtype.ext
 93524      funext k
 93525      show evenShiftFun (c • (x : ℕ → ℂ)) k = c • evenShiftFun (x : ℕ → ℂ) k
 93526      unfold evenShiftFun
 93527      by_cases h : k % 2 = 0 <;> simp [h]
 93528  
 93529  def oddShiftLM : ellTwo →ₗ[ℂ] ellTwo where
 93530    toFun x := ⟨oddShiftFun (x : ℕ → ℂ), oddShiftFun_memℓp x⟩
 93531    map_add' x y := by
 93532      apply Subtype.ext
 93533      funext k
 93534      show oddShiftFun ((x : ℕ → ℂ) + (y : ℕ → ℂ)) k
 93535          = oddShiftFun (x : ℕ → ℂ) k + oddShiftFun (y : ℕ → ℂ) k
 93536      unfold oddShiftFun
 93537      by_cases h : k % 2 = 1 <;> simp [h]
 93538    map_smul' c x := by
 93539      apply Subtype.ext
 93540      funext k
 93541      show oddShiftFun (c • (x : ℕ → ℂ)) k = c • oddShiftFun (x : ℕ → ℂ) k
 93542      unfold oddShiftFun
 93543      by_cases h : k % 2 = 1 <;> simp [h]
 93544  
 93545  def coEvenLM : ellTwo →ₗ[ℂ] ellTwo where
 93546    toFun y := ⟨coEvenFun (y : ℕ → ℂ), coEvenFun_memℓp y⟩
 93547    map_add' x y := by
 93548      apply Subtype.ext
 93549      funext n
 93550      show coEvenFun ((x : ℕ → ℂ) + (y : ℕ → ℂ)) n
 93551          = coEvenFun (x : ℕ → ℂ) n + coEvenFun (y : ℕ → ℂ) n
 93552      unfold coEvenFun
 93553      simp
 93554    map_smul' c x := by
 93555      apply Subtype.ext
 93556      funext n
 93557      show coEvenFun (c • (x : ℕ → ℂ)) n = c • coEvenFun (x : ℕ → ℂ) n
 93558      unfold coEvenFun
 93559      simp
 93560  
 93561  def coOddLM : ellTwo →ₗ[ℂ] ellTwo where
 93562    toFun y := ⟨coOddFun (y : ℕ → ℂ), coOddFun_memℓp y⟩
 93563    map_add' x y := by
 93564      apply Subtype.ext
 93565      funext n
 93566      show coOddFun ((x : ℕ → ℂ) + (y : ℕ → ℂ)) n
 93567          = coOddFun (x : ℕ → ℂ) n + coOddFun (y : ℕ → ℂ) n
 93568      unfold coOddFun
 93569      simp
 93570    map_smul' c x := by
 93571      apply Subtype.ext
 93572      funext n
 93573      show coOddFun (c • (x : ℕ → ℂ)) n = c • coOddFun (x : ℕ → ℂ) n
 93574      unfold coOddFun
 93575      simp
 93576  
 93577  theorem norm_sq_eq_tsum (z : ellTwo) :
 93578      ‖z‖ ^ (2 : ℝ≥0∞).toReal
 93579        = ∑' k, ‖(z : ℕ → ℂ) k‖ ^ (2 : ℝ≥0∞).toReal :=
 93580    lp.norm_rpow_eq_tsum (by norm_num) z
 93581  
 93582  theorem sq_le_of_rpow_le {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b)
 93583      (h : a ^ (2 : ℝ≥0∞).toReal ≤ b ^ (2 : ℝ≥0∞).toReal) : a ≤ b := by
 93584    have h2 : (2 : ℝ≥0∞).toReal = 2 := by norm_num
 93585    rw [h2] at h
 93586    rw [Real.rpow_two, Real.rpow_two] at h
 93587    calc a = Real.sqrt (a ^ 2) := (Real.sqrt_sq ha).symm
 93588      _ ≤ Real.sqrt (b ^ 2) := Real.sqrt_le_sqrt h
 93589      _ = b := Real.sqrt_sq hb
 93590  
 93591  theorem evenShiftLM_norm (x : ellTwo) : ‖evenShiftLM x‖ ≤ 1 * ‖x‖ := by
 93592    rw [one_mul]
 93593    refine sq_le_of_rpow_le (norm_nonneg _) (norm_nonneg _) (le_of_eq ?_)
 93594    rw [norm_sq_eq_tsum, norm_sq_eq_tsum]
 93595    show (∑' k, ‖evenShiftFun (x : ℕ → ℂ) k‖ ^ (2 : ℝ≥0∞).toReal) = _
 93596    rw [← Function.Injective.tsum_eq double_injective
 93597      (evenShiftFun_support' (x : ℕ → ℂ))]
 93598    congr 1
 93599    funext n
 93600    show ‖evenShiftFun (x : ℕ → ℂ) (2 * n)‖ ^ (2 : ℝ≥0∞).toReal = _
 93601    rw [evenShiftFun_double]
 93602  
 93603  theorem oddShiftLM_norm (x : ellTwo) : ‖oddShiftLM x‖ ≤ 1 * ‖x‖ := by
 93604    rw [one_mul]
 93605    refine sq_le_of_rpow_le (norm_nonneg _) (norm_nonneg _) (le_of_eq ?_)
 93606    rw [norm_sq_eq_tsum, norm_sq_eq_tsum]
 93607    show (∑' k, ‖oddShiftFun (x : ℕ → ℂ) k‖ ^ (2 : ℝ≥0∞).toReal) = _
 93608    rw [← Function.Injective.tsum_eq double_succ_injective
 93609      (oddShiftFun_support' (x : ℕ → ℂ))]
 93610    congr 1
 93611    funext n
 93612    show ‖oddShiftFun (x : ℕ → ℂ) (2 * n + 1)‖ ^ (2 : ℝ≥0∞).toReal = _
 93613    rw [oddShiftFun_double]
 93614  
 93615  theorem coEvenLM_norm (y : ellTwo) : ‖coEvenLM y‖ ≤ 1 * ‖y‖ := by
 93616    rw [one_mul]
 93617    have hy : Summable (fun k => ‖(y : ℕ → ℂ) k‖ ^ (2 : ℝ≥0∞).toReal) :=
 93618      (lp.memℓp y).summable (by norm_num)
 93619    have hc : Summable
 93620        (fun n => ‖coEvenFun (y : ℕ → ℂ) n‖ ^ (2 : ℝ≥0∞).toReal) := by
 93621      have h := coEvenFun_memℓp y
 93622      rw [memℓp_two_iff_summable] at h
 93623      exact h
 93624    refine sq_le_of_rpow_le (norm_nonneg _) (norm_nonneg _) ?_
 93625    rw [norm_sq_eq_tsum, norm_sq_eq_tsum]
 93626    show (∑' n, ‖coEvenFun (y : ℕ → ℂ) n‖ ^ (2 : ℝ≥0∞).toReal) ≤ _
 93627    refine Summable.tsum_le_tsum_of_inj (fun n => 2 * n) double_injective
 93628      (fun k _ => by positivity) (fun n => le_of_eq rfl) hc hy
 93629  
 93630  theorem coOddLM_norm (y : ellTwo) : ‖coOddLM y‖ ≤ 1 * ‖y‖ := by
 93631    rw [one_mul]
 93632    have hy : Summable (fun k => ‖(y : ℕ → ℂ) k‖ ^ (2 : ℝ≥0∞).toReal) :=
 93633      (lp.memℓp y).summable (by norm_num)
 93634    have hc : Summable
 93635        (fun n => ‖coOddFun (y : ℕ → ℂ) n‖ ^ (2 : ℝ≥0∞).toReal) := by
 93636      have h := coOddFun_memℓp y
 93637      rw [memℓp_two_iff_summable] at h
 93638      exact h
 93639    refine sq_le_of_rpow_le (norm_nonneg _) (norm_nonneg _) ?_
 93640    rw [norm_sq_eq_tsum, norm_sq_eq_tsum]
 93641    show (∑' n, ‖coOddFun (y : ℕ → ℂ) n‖ ^ (2 : ℝ≥0∞).toReal) ≤ _
 93642    refine Summable.tsum_le_tsum_of_inj (fun n => 2 * n + 1) double_succ_injective
 93643      (fun k _ => by positivity) (fun n => le_of_eq rfl) hc hy
 93644  
 93645  /-- u : o mergulho par (isometria). -/
 93646  def evenShift : ellTwo →L[ℂ] ellTwo :=
 93647    LinearMap.mkContinuous evenShiftLM 1 evenShiftLM_norm
 93648  
 93649  /-- v : o mergulho ímpar (isometria). -/
 93650  def oddShift : ellTwo →L[ℂ] ellTwo :=
 93651    LinearMap.mkContinuous oddShiftLM 1 oddShiftLM_norm
 93652  
 93653  /-- cE : a retração par. -/
 93654  def coEven : ellTwo →L[ℂ] ellTwo :=
 93655    LinearMap.mkContinuous coEvenLM 1 coEvenLM_norm
 93656  
 93657  /-- cO : a retração ímpar. -/
 93658  def coOdd : ellTwo →L[ℂ] ellTwo :=
 93659    LinearMap.mkContinuous coOddLM 1 coOddLM_norm
 93660  
 93661  /-! ## D — as identidades da bipartição (PONTUAIS) -/
 93662  
 93663  /-- [KERNEL] ★ cE · u = 1. -/
 93664  theorem coEven_evenShift : coEven * evenShift = 1 := by
 93665    ext x n
 93666    show coEvenFun (evenShiftFun (x : ℕ → ℂ)) n = (x : ℕ → ℂ) n
 93667    unfold coEvenFun
 93668    rw [evenShiftFun_double]
 93669  
 93670  /-- [KERNEL] ★ cO · v = 1. -/
 93671  theorem coOdd_oddShift : coOdd * oddShift = 1 := by
 93672    ext x n
 93673    show coOddFun (oddShiftFun (x : ℕ → ℂ)) n = (x : ℕ → ℂ) n
 93674    unfold coOddFun
 93675    rw [oddShiftFun_double]
 93676  
 93677  /-- [KERNEL] ★★ A BIPARTIÇÃO: u·cE + v·cO = 1 — a casa é DUAS cópias
 93678      de si mesma (a marca das álgebras infinitas). -/
 93679  theorem shift_partition :
 93680      evenShift * coEven + oddShift * coOdd = 1 := by
 93681    ext y k
 93682    show evenShiftFun (coEvenFun (y : ℕ → ℂ)) k
 93683        + oddShiftFun (coOddFun (y : ℕ → ℂ)) k = (y : ℕ → ℂ) k
 93684    unfold evenShiftFun oddShiftFun coEvenFun coOddFun
 93685    by_cases h : k % 2 = 0
 93686    · rw [if_pos h, if_neg (by omega)]
 93687      have hk : 2 * (k / 2) = k := by omega
 93688      rw [hk, add_zero]
 93689    · rw [if_neg h, if_pos (by omega : k % 2 = 1)]
 93690      have hk : 2 * (k / 2) + 1 = k := by omega
 93691      rw [hk, zero_add]
 93692  
 93693  /-! ## E — o contrato do traço limitado e O TEOREMA -/
 93694  
 93695  /-- [DATA — o contrato do traço limitado] linear + positivo-real +
 93696      *-simétrico + tracial (star = adjunto da C*-face). Normalidade NÃO
 93697      é exigida: o teorema mata até os não-normais. -/
 93698  structure TracialState where
 93699    φ : (ellTwo →L[ℂ] ellTwo) → ℂ
 93700    map_add : ∀ a b, φ (a + b) = φ a + φ b
 93701    map_smul : ∀ (c : ℂ) a, φ (c • a) = c * φ a
 93702    pos_real : ∀ a, ∃ r : ℝ, 0 ≤ r ∧ φ (star a * a) = (r : ℂ)
 93703    star_symm : ∀ a, φ (star a) = conj (φ a)
 93704    tracial : ∀ a b, φ (a * b) = φ (b * a)
 93705  
 93706  /-- [KERNEL] ★★ A BIPARTIÇÃO MATA φ(1): φ(1) = φ(cE·u) = φ(u·cE) e
 93707      φ(1) = φ(cO·v) = φ(v·cO); somando, 2φ(1) = φ(u·cE + v·cO) = φ(1). -/
 93708  theorem tracial_one_eq_zero (T : TracialState) : T.φ 1 = 0 := by
 93709    have h1 : T.φ 1 = T.φ (evenShift * coEven) := by
 93710      rw [← coEven_evenShift]
 93711      exact T.tracial coEven evenShift
 93712    have h2 : T.φ 1 = T.φ (oddShift * coOdd) := by
 93713      rw [← coOdd_oddShift]
 93714      exact T.tracial coOdd oddShift
 93715    have hsum : T.φ 1 + T.φ 1
 93716        = T.φ (evenShift * coEven + oddShift * coOdd) := by
 93717      rw [T.map_add, ← h1, ← h2]
 93718    rw [shift_partition] at hsum
 93719    have h3 : T.φ 1 + T.φ 1 - T.φ 1 = T.φ 1 - T.φ 1 := by rw [hsum]
 93720    simpa using h3
 93721  
 93722  /-- [KERNEL] ★★★ O TEOREMA DO TRAÇO ZERO: todo estado tracial sobre
 93723      B(ℓ²) é IDENTICAMENTE ZERO — "o único traço é zero" (v117), agora
 93724      no nível da álgebra, pelo argumento quadrático da positividade. -/
 93725  theorem tracial_state_is_zero (T : TracialState)
 93726      (a : ellTwo →L[ℂ] ellTwo) : T.φ a = 0 := by
 93727    by_contra hne
 93728    have hApos : 0 < ‖T.φ a‖ := norm_pos_iff.mpr hne
 93729    -- a fase w com |w| = 1 e w·φ(a) = ‖φ(a)‖
 93730    set w : ℂ := conj (T.φ a) / (‖T.φ a‖ : ℂ) with hw
 93731    have hwa : w * T.φ a = (‖T.φ a‖ : ℂ) := by
 93732      rw [hw, div_mul_eq_mul_div]
 93733      rw [Complex.conj_mul']
 93734      rw [div_eq_iff (by
 93735        simpa using ne_of_gt hApos : ((‖T.φ a‖ : ℝ) : ℂ) ≠ 0)]
 93736      norm_cast
 93737      ring
 93738    have hwmod : w * conj w = 1 := by
 93739      rw [hw]
 93740      rw [map_div₀, Complex.conj_conj, Complex.conj_ofReal]
 93741      rw [div_mul_div_comm, Complex.conj_mul']
 93742      rw [div_eq_one_iff_eq (by
 93743        have : ((‖T.φ a‖ : ℝ) : ℂ) ≠ 0 := by simpa using ne_of_gt hApos
 93744        exact mul_ne_zero this this)]
 93745      norm_cast
 93746      ring
 93747    obtain ⟨r, hr, hφaa⟩ := T.pos_real a
 93748    -- para todo t real, 0 ≤ 2t‖φ(a)‖ + t²r (a positividade da forma)
 93749    have hkey : ∀ t : ℝ, 0 ≤ 2 * t * ‖T.φ a‖ + t ^ 2 * r := by
 93750      intro t
 93751      set z : ℂ := (t : ℂ) * w with hz
 93752      set b : ellTwo →L[ℂ] ellTwo := 1 + z • a with hb
 93753      obtain ⟨s, hs, hφbb⟩ := T.pos_real b
 93754      -- star b * b expandido
 93755      have hstar : star b = 1 + conj z • star a := by
 93756        rw [hb, star_add, star_one, star_smul]
 93757        rfl
 93758      have hexp : star b * b
 93759          = 1 + z • a + conj z • star a
 93760            + (conj z * z) • (star a * a) := by
 93761        rw [hb, hstar]
 93762        have hsm : (conj z • star a) * (z • a)
 93763            = (conj z * z) • (star a * a) := by
 93764          rw [smul_mul_assoc, mul_smul_comm, smul_smul]
 93765        rw [add_mul]
 93766        rw [mul_add, mul_add]
 93767        simp only [one_mul, mul_one]
 93768        rw [hsm]
 93769        abel
 93770      -- φ do produto
 93771      have hφexp : T.φ (star b * b)
 93772          = z * T.φ a + conj z * conj (T.φ a) + (conj z * z) * (r : ℂ) := by
 93773        rw [hexp]
 93774        rw [T.map_add, T.map_add, T.map_add]
 93775        rw [T.map_smul, T.map_smul, T.map_smul]
 93776        rw [tracial_one_eq_zero T, T.star_symm, hφaa]
 93777        ring
 93778      -- os termos com a fase
 93779      have hz1 : z * T.φ a = ((t * ‖T.φ a‖ : ℝ) : ℂ) := by
 93780        rw [hz, mul_assoc, hwa]
 93781        norm_cast
 93782      have hz2 : conj z * conj (T.φ a) = ((t * ‖T.φ a‖ : ℝ) : ℂ) := by
 93783        have : conj z * conj (T.φ a) = conj (z * T.φ a) :=
 93784          (map_mul (starRingEnd ℂ) z (T.φ a)).symm
 93785        rw [this, hz1, Complex.conj_ofReal]
 93786      have hz3 : conj z * z = ((t ^ 2 : ℝ) : ℂ) := by
 93787        rw [hz, map_mul, Complex.conj_ofReal]
 93788        have : (t : ℂ) * conj w * ((t : ℂ) * w) = (t : ℂ) * (t : ℂ) * (w * conj w) := by
 93789          ring
 93790        rw [this, hwmod]
 93791        norm_cast
 93792        ring
 93793      rw [hz1, hz2, hz3] at hφexp
 93794      rw [hφbb] at hφexp
 93795      -- s real = expressão real: extrair a igualdade em ℝ
 93796      have hreal : (s : ℂ)
 93797          = ((t * ‖T.φ a‖ + t * ‖T.φ a‖ + t ^ 2 * r : ℝ) : ℂ) := by
 93798        rw [hφexp]
 93799        push_cast
 93800        ring
 93801      have hs_eq : s = t * ‖T.φ a‖ + t * ‖T.φ a‖ + t ^ 2 * r :=
 93802        Complex.ofReal_inj.mp hreal
 93803      have : 0 ≤ t * ‖T.φ a‖ + t * ‖T.φ a‖ + t ^ 2 * r := by
 93804        rw [← hs_eq]
 93805        exact hs
 93806      linarith
 93807    -- o t que refuta: t₀ = −‖φ(a)‖/(r+1)
 93808    set A := ‖T.φ a‖ with hA
 93809    have hr1 : (0 : ℝ) < r + 1 := by linarith
 93810    set t₀ : ℝ := -(A / (r + 1)) with ht₀
 93811    have h2 := hkey t₀
 93812    have h3 : (2 * t₀ * A + t₀ ^ 2 * r) * (r + 1) ^ 2
 93813        = -(A ^ 2 * (r + 2)) := by
 93814      rw [ht₀]
 93815      field_simp
 93816      ring
 93817    have h4 : 0 ≤ -(A ^ 2 * (r + 2)) := by
 93818      rw [← h3]
 93819      exact mul_nonneg h2 (by positivity)
 93820    nlinarith [h4, hApos]
 93821  
 93822  /-! ## F — B(ℓ²) como álgebra de von Neumann -/
 93823  
 93824  /-- [KERNEL] ★★ O PRIMEIRO OBJETO DE VON NEUMANN DO PROGRAMA:
 93825      B(ℓ²) — o bicomutante de tudo é tudo. -/
 93826  def fullAlgebra : VonNeumannAlgebra ellTwo where
 93827    toStarSubalgebra := ⊤
 93828    centralizer_centralizer' := by
 93829      ext x
 93830      constructor
 93831      · intro _
 93832        show x ∈ (⊤ : StarSubalgebra ℂ (ellTwo →L[ℂ] ellTwo)).carrier
 93833        exact trivial
 93834      · intro _ y hy
 93835        exact (hy x trivial).symm
 93836  
 93837  /-- [KERNEL] ★ a bipartição MORA na álgebra de von Neumann. -/
 93838  theorem bipartition_mem_fullAlgebra :
 93839      evenShift ∈ (fullAlgebra : Set (ellTwo →L[ℂ] ellTwo))
 93840        ∧ coEven ∈ (fullAlgebra : Set (ellTwo →L[ℂ] ellTwo)) := by
 93841    constructor <;> exact trivial
 93842  
 93843  end
 93844  
 93845  end TGLExt
 93846  ''',
 93847      "TGLExt/SemifiniteWeight.lean":
 93848  r'''import TGLExt.TracelessAlgebra
 93849  
 93850  set_option autoImplicit false
 93851  set_option linter.unusedSectionVars false
 93852  set_option maxHeartbeats 1000000
 93853  
 93854  /-!
 93855  # O SEGUNDO TIJOLO: o PESO que sobrevive — Tr em kernel, e ∞ = 2∞
 93856    [TGLExt — v120, o incremento 41 do programa SemifiniteAnalysis]
 93857  
 93858  O v119 provou que o ESTADO tracial morre pela bipartição (2φ(1)=φ(1)
 93859  com φ(1) finito ⟹ φ=0). Esta pedra constrói o PESO semifinito Tr e
 93860  prova POR QUE ele sobrevive à mesma bipartição:
 93861  
 93862  * `opWeight` — o peso diagonal Tr(a) = Σₙ ⟨eₙ, a eₙ⟩ ∈ [0,∞],
 93863    valorado em ℝ≥0∞ (o peso NÃO é um funcional limitado — é a régua
 93864    não-limitada que o tipo I∞ ainda admite);
 93865  * ★★ `opWeight_one_top` — Tr(1) = ∞: a casa inteira pesa INFINITO;
 93866  * ★★★ `opWeight_atom_one` — **Tr(P_Nome) = 1 = ω(I)**: o átomo do
 93867    Nome pesa EXATAMENTE 1 sob o peso verdadeiro da álgebra plena — a
 93868    terceira face da mesma identidade (dimOrTop v76; canto de Breuer
 93869    v106; agora o Tr operatorial);
 93870  * ★★ `opWeight_halving_invariant` — O PESO ABSORVE A BIPARTIÇÃO:
 93871    Tr(u·a·c_E) = Tr(a) — a meia-casa pesa o mesmo que a casa;
 93872  * ★★★ `state_dies_weight_survives` — O TEOREMA-SÍNTESE: o estado
 93873    morre (v119), o peso vale ∞ na unidade, e a bipartição é ABSORVIDA
 93874    (∞ = 2∞ é consistente; φ(1) = 2φ(1) finito não é). É a distinção
 93875    I∞/III posta em kernel: o que decide é ONDE a régua estoura.
 93876  
 93877  O QUE FALTA (nomeado): normalidade do peso (continuidade σ-fraca),
 93878  a teoria GERAL de pesos sobre vN, e o fator concreto SEM NENHUM peso
 93879  semifinito (Araki–Woods/Powers) = III₁ — o programa, pedra a pedra.
 93880  O V2 segue RESERVADO (lição v103, décima aplicação).
 93881  
 93882  β jamais literal. Sem sorry, sem axiom.
 93883  -/
 93884  
 93885  namespace TGLExt
 93886  
 93887  open scoped ENNReal
 93888  
 93889  noncomputable section
 93890  
 93891  /-! ## A — o peso diagonal -/
 93892  
 93893  /-- o peso diagonal: Tr(a) = Σₙ ⟨eₙ, a eₙ⟩ (parte real, em [0,∞]).
 93894      Nos positivos é O peso canônico; a fórmula é total. -/
 93895  def opWeight (a : ellTwo →L[ℂ] ellTwo) : ℝ≥0∞ :=
 93896    ∑' n, ENNReal.ofReal ((a (inscriptions n) : ℕ → ℂ) n).re
 93897  
 93898  theorem opWeight_term (a : ellTwo →L[ℂ] ellTwo) (n : ℕ) :
 93899      ((a (inscriptions n) : ℕ → ℂ) n).re
 93900        = (inner ℂ (inscriptions n) (a (inscriptions n))).re := by
 93901    rw [coord_eq_inner]
 93902  
 93903  /-! ## B — a casa pesa infinito -/
 93904  
 93905  /-- [KERNEL] ★★ Tr(1) = ∞: cada inscrição pesa 1 e há infinitas —
 93906      o peso NÃO é um estado (a régua não-limitada). -/
 93907  theorem opWeight_one_top : opWeight 1 = ⊤ := by
 93908    unfold opWeight
 93909    have hterm : ∀ n : ℕ,
 93910        ENNReal.ofReal ((((1 : ellTwo →L[ℂ] ellTwo) (inscriptions n) : ℕ → ℂ) n).re)
 93911          = 1 := by
 93912      intro n
 93913      have h1 : ((1 : ellTwo →L[ℂ] ellTwo) (inscriptions n) : ℕ → ℂ) n
 93914          = (inscriptions n : ℕ → ℂ) n := rfl
 93915      rw [h1, inscriptions_apply, if_pos rfl]
 93916      norm_num
 93917    rw [tsum_congr hterm]
 93918    exact ENNReal.tsum_const_eq_top_of_ne_zero one_ne_zero
 93919  
 93920  /-! ## C — o Nome pesa 1 sob o Tr verdadeiro -/
 93921  
 93922  /-- [KERNEL] ★★★ Tr(P_Nome) = 1 = ω(I): a terceira face da identidade
 93923      do canto — o átomo do Nome pesa exatamente 1 sob o peso da álgebra
 93924      plena. -/
 93925  theorem opWeight_atom_one : opWeight firstAtom.starProjection = 1 := by
 93926    unfold opWeight
 93927    have hterm : ∀ n : ℕ,
 93928        ENNReal.ofReal (((firstAtom.starProjection (inscriptions n) : ℕ → ℂ) n).re)
 93929          = if n = 0 then 1 else 0 := by
 93930      intro n
 93931      rcases Nat.eq_zero_or_pos n with rfl | hn
 93932      · have hmem : firstInscription ∈ firstAtom :=
 93933          Submodule.mem_span_singleton_self _
 93934        have hP0 : firstAtom.starProjection (inscriptions 0) = firstInscription := by
 93935          show firstAtom.starProjection firstInscription = firstInscription
 93936          exact Submodule.starProjection_eq_self_iff.mpr hmem
 93937        rw [hP0, if_pos rfl]
 93938        show ENNReal.ofReal (((firstInscription : ℕ → ℂ) 0).re) = 1
 93939        unfold firstInscription
 93940        rw [inscriptions_apply, if_pos rfl]
 93941        norm_num
 93942      · have hP0 : firstAtom.starProjection (inscriptions n) = 0 := by
 93943          unfold firstAtom
 93944          rw [Submodule.starProjection_singleton ℂ]
 93945          have hinner : inner ℂ firstInscription (inscriptions n) = 0 := by
 93946            unfold firstInscription
 93947            rw [coord_eq_inner, inscriptions_apply,
 93948              if_neg (by omega : ¬ (0 : ℕ) = n)]
 93949          rw [hinner, zero_div, zero_smul]
 93950        rw [hP0, if_neg (by omega : ¬ n = 0)]
 93951        have h0 : ((0 : ellTwo) : ℕ → ℂ) n = 0 := by
 93952          rw [lp.coeFn_zero]
 93953          rfl
 93954        rw [h0]
 93955        norm_num
 93956    rw [tsum_congr hterm]
 93957    rw [tsum_eq_single 0 (fun b hb => by simp [hb])]
 93958    rw [if_pos rfl]
 93959  
 93960  /-! ## D — o peso ABSORVE a bipartição -/
 93961  
 93962  theorem coEven_inscription_even (n : ℕ) :
 93963      coEven (inscriptions (2 * n)) = inscriptions n := by
 93964    apply Subtype.ext
 93965    funext m
 93966    show (inscriptions (2 * n) : ℕ → ℂ) (2 * m) = (inscriptions n : ℕ → ℂ) m
 93967    rw [inscriptions_apply, inscriptions_apply]
 93968    by_cases h : m = n
 93969    · rw [if_pos (by omega), if_pos h]
 93970    · rw [if_neg (by omega), if_neg h]
 93971  
 93972  theorem coEven_inscription_odd (n : ℕ) (hn : n % 2 = 1) :
 93973      coEven (inscriptions n) = 0 := by
 93974    apply Subtype.ext
 93975    funext m
 93976    show (inscriptions n : ℕ → ℂ) (2 * m) = ((0 : ellTwo) : ℕ → ℂ) m
 93977    rw [inscriptions_apply, if_neg (by omega : 2 * m ≠ n)]
 93978    rw [lp.coeFn_zero]
 93979    rfl
 93980  
 93981  theorem evenShift_coord (x : ellTwo) (n : ℕ) :
 93982      ((evenShift x : ellTwo) : ℕ → ℂ) (2 * n) = (x : ℕ → ℂ) n := by
 93983    show evenShiftFun (x : ℕ → ℂ) (2 * n) = (x : ℕ → ℂ) n
 93984    exact evenShiftFun_double _ n
 93985  
 93986  /-- [KERNEL] ★★ O PESO ABSORVE A BIPARTIÇÃO: Tr(u·a·c_E) = Tr(a) —
 93987      a meia-casa pesa o mesmo que a casa inteira. -/
 93988  theorem opWeight_halving_invariant (a : ellTwo →L[ℂ] ellTwo) :
 93989      opWeight (evenShift * a * coEven) = opWeight a := by
 93990    unfold opWeight
 93991    rw [← Function.Injective.tsum_eq double_injective (f := fun k =>
 93992      ENNReal.ofReal ((((evenShift * a * coEven) (inscriptions k) : ℕ → ℂ) k).re)) ?_]
 93993    · congr 1
 93994      funext n
 93995      have hchain : ((evenShift * a * coEven) (inscriptions (2 * n)) : ℕ → ℂ) (2 * n)
 93996          = ((a (inscriptions n) : ellTwo) : ℕ → ℂ) n := by
 93997        show ((evenShift (a (coEven (inscriptions (2 * n)))) : ellTwo) : ℕ → ℂ) (2 * n) = _
 93998        rw [coEven_inscription_even]
 93999        exact evenShift_coord (a (inscriptions n)) n
 94000      show ENNReal.ofReal ((((evenShift * a * coEven) (inscriptions (2 * n)) : ℕ → ℂ) (2 * n)).re) = _
 94001      rw [hchain]
 94002    · intro k hk
 94003      by_contra hr
 94004      have hodd : k % 2 = 1 := by
 94005        by_contra h
 94006        exact hr ⟨k / 2, show 2 * (k / 2) = k by omega⟩
 94007      have hzero : (evenShift * a * coEven) (inscriptions k) = 0 := by
 94008        show evenShift (a (coEven (inscriptions k))) = 0
 94009        rw [coEven_inscription_odd k hodd, map_zero, map_zero]
 94010      apply hk
 94011      show ENNReal.ofReal ((((evenShift * a * coEven) (inscriptions k) : ℕ → ℂ) k).re) = 0
 94012      rw [hzero]
 94013      have h0 : ((0 : ellTwo) : ℕ → ℂ) k = 0 := by
 94014        rw [lp.coeFn_zero]
 94015        rfl
 94016      rw [h0]
 94017      norm_num
 94018  
 94019  /-! ## E — O TEOREMA-SÍNTESE: onde a régua estoura decide o tipo -/
 94020  
 94021  /-- [KERNEL] ★★★ O ESTADO MORRE, O PESO SOBREVIVE: (i) todo estado
 94022      tracial é zero (v119); (ii) Tr(1) = ∞; (iii) a bipartição é
 94023      ABSORVIDA pelo peso (Tr(u·1·c_E) = Tr(1); ∞ = 2∞ é consistente —
 94024      φ(1) = 2φ(1) finito não é). A distinção I∞/III em kernel: o tipo
 94025      é decidido por ONDE a régua estoura. -/
 94026  theorem state_dies_weight_survives :
 94027      (∀ T : TracialState, ∀ a, T.φ a = 0)
 94028        ∧ opWeight 1 = ⊤
 94029        ∧ opWeight (evenShift * 1 * coEven) = opWeight 1 :=
 94030    ⟨tracial_state_is_zero, opWeight_one_top, opWeight_halving_invariant 1⟩
 94031  
 94032  end
 94033  
 94034  end TGLExt
 94035  ''',
 94036      "TGLExt/FusedWitness.lean":
 94037  r'''import TGLExt.SemifiniteWeight
 94038  
 94039  set_option autoImplicit false
 94040  set_option linter.unusedSectionVars false
 94041  set_option maxHeartbeats 1000000
 94042  
 94043  /-!
 94044  # A FUSÃO: a representação fiel DENTRO das fibras — nenhuma direção cega
 94045    [TGLExt — v123, o incremento 42 do programa SemifiniteAnalysis]
 94046  
 94047  O v118 construiu a rep fiel U(g) em L²(ℝ⁴) e nomeou o resíduo curto da
 94048  testemunha: "a FUSÃO da rep às fibras da rede". Esta pedra a executa:
 94049  
 94050  * `fusedFiber` = cauda × L²(ℝ⁴) com a norma L² do produto (WithLp 2) —
 94051    a fibra carrega a ISOTONIA (caudas ∞-dim, v106) E a REPRESENTAÇÃO
 94052    (L², v118) simultaneamente;
 94053  * `regularRepEquiv` — U(g) elevado a equivalência isométrica (inversa
 94054    U(g⁻¹), pela lei de grupo provada);
 94055  * `prodL2CongrLI`/`prodL2MapLI` — (equi)isometrias componente a
 94056    componente no produto L² (norma preservada pelo produto interno de
 94057    ProdL2 + inner_map_map);
 94058  * ★★★ `theFusedWitness : FullWitnessData` — a testemunha FUNDIDA:
 94059    Poincaré age nas regiões (fiel, v116) E DENTRO das fibras (fiel,
 94060    pela componente L² do v118);
 94061  * ★★★ `fused_fiber_faithful` — NENHUMA DIREÇÃO É CEGA NAS FIBRAS:
 94062    para TODO g ≠ 1 existe ξ na fibra com U_g ξ ≠ ξ; ★★
 94063    `fused_boost_moves_fiber` — o corolário que SUPERA a honestidade do
 94064    v116 (`proper_sector_fibers_blind`): o boost agora move vetores
 94065    DENTRO da fibra da rede covariante.
 94066  
 94067  O QUE RESTA (nomeado, sem véu): o resíduo formal da testemunha é
 94068  AGORA SÓ III₁ (o fator sem peso semifinito — Araki–Woods). O
 94069  `qgClosureCertificateV2` segue RESERVADO (lição v103, 11ª aplicação):
 94070  a fusão é necessária, não suficiente.
 94071  
 94072  β jamais literal. Sem sorry, sem axiom.
 94073  -/
 94074  
 94075  namespace TGLExt
 94076  
 94077  open scoped Classical ENNReal
 94078  
 94079  noncomputable section
 94080  
 94081  /-! ## A — U(g) como equivalência isométrica -/
 94082  
 94083  theorem regularRep_left_inv (g : PoincareGroup) (F : SpacetimeL2) :
 94084      regularRep g⁻¹ (regularRep g F) = F := by
 94085    rw [← regularRep_mul, inv_mul_cancel, regularRep_one]
 94086  
 94087  theorem regularRep_right_inv (g : PoincareGroup) (F : SpacetimeL2) :
 94088      regularRep g (regularRep g⁻¹ F) = F := by
 94089    rw [← regularRep_mul, mul_inv_cancel, regularRep_one]
 94090  
 94091  /-- U(g) como equivalência isométrica de L². -/
 94092  def regularRepEquiv (g : PoincareGroup) : SpacetimeL2 ≃ₗᵢ[ℂ] SpacetimeL2 :=
 94093    { toFun := regularRep g
 94094      invFun := regularRep g⁻¹
 94095      map_add' := (regularRep g).map_add
 94096      map_smul' := (regularRep g).map_smul
 94097      left_inv := regularRep_left_inv g
 94098      right_inv := regularRep_right_inv g
 94099      norm_map' := (regularRep g).norm_map }
 94100  
 94101  theorem regularRepEquiv_apply (g : PoincareGroup) (F : SpacetimeL2) :
 94102      regularRepEquiv g F = regularRep g F := rfl
 94103  
 94104  /-! ## B — (equi)isometrias componente a componente no produto L² -/
 94105  
 94106  section ProdMaps
 94107  
 94108  variable {E F E' F' : Type}
 94109  variable [NormedAddCommGroup E] [InnerProductSpace ℂ E]
 94110  variable [NormedAddCommGroup F] [InnerProductSpace ℂ F]
 94111  variable [NormedAddCommGroup E'] [InnerProductSpace ℂ E']
 94112  variable [NormedAddCommGroup F'] [InnerProductSpace ℂ F']
 94113  
 94114  /-- a equivalência isométrica componente a componente em WithLp 2. -/
 94115  def prodL2CongrLI (A : E ≃ₗᵢ[ℂ] E') (B : F ≃ₗᵢ[ℂ] F') :
 94116      WithLp 2 (E × F) ≃ₗᵢ[ℂ] WithLp 2 (E' × F') :=
 94117    { toLinearEquiv :=
 94118        (WithLp.linearEquiv 2 ℂ (E × F)).trans
 94119          ((A.toLinearEquiv.prodCongr B.toLinearEquiv).trans
 94120            (WithLp.linearEquiv 2 ℂ (E' × F')).symm)
 94121      norm_map' := fun x => by
 94122        set y := ((WithLp.linearEquiv 2 ℂ (E × F)).trans
 94123          ((A.toLinearEquiv.prodCongr B.toLinearEquiv).trans
 94124            (WithLp.linearEquiv 2 ℂ (E' × F')).symm)) x with hy
 94125        have hfst : (WithLp.ofLp y).1 = A (WithLp.ofLp x).1 := rfl
 94126        have hsnd : (WithLp.ofLp y).2 = B (WithLp.ofLp x).2 := rfl
 94127        have hinner : (inner ℂ y y : ℂ) = inner ℂ x x := by
 94128          rw [WithLp.prod_inner_apply, WithLp.prod_inner_apply, hfst, hsnd,
 94129            A.inner_map_map, B.inner_map_map]
 94130        have hsq : ‖y‖ ^ 2 = ‖x‖ ^ 2 := by
 94131          rw [inner_self_eq_norm_sq_to_K (𝕜 := ℂ),
 94132            inner_self_eq_norm_sq_to_K (𝕜 := ℂ)] at hinner
 94133          exact_mod_cast hinner
 94134        calc ‖y‖ = Real.sqrt (‖y‖ ^ 2) := (Real.sqrt_sq (norm_nonneg _)).symm
 94135          _ = Real.sqrt (‖x‖ ^ 2) := by rw [hsq]
 94136          _ = ‖x‖ := Real.sqrt_sq (norm_nonneg _) }
 94137  
 94138  theorem prodL2CongrLI_fst (A : E ≃ₗᵢ[ℂ] E') (B : F ≃ₗᵢ[ℂ] F')
 94139      (x : WithLp 2 (E × F)) :
 94140      WithLp.fst (prodL2CongrLI A B x) = A (WithLp.fst x) := rfl
 94141  
 94142  theorem prodL2CongrLI_snd (A : E ≃ₗᵢ[ℂ] E') (B : F ≃ₗᵢ[ℂ] F')
 94143      (x : WithLp 2 (E × F)) :
 94144      WithLp.snd (prodL2CongrLI A B x) = B (WithLp.snd x) := rfl
 94145  
 94146  /-- a isometria componente a componente (não-equivalência). -/
 94147  def prodL2MapLI (A : E →ₗᵢ[ℂ] E') (B : F →ₗᵢ[ℂ] F') :
 94148      WithLp 2 (E × F) →ₗᵢ[ℂ] WithLp 2 (E' × F') :=
 94149    { toLinearMap :=
 94150        ((WithLp.linearEquiv 2 ℂ (E' × F')).symm.toLinearMap.comp
 94151          ((A.toLinearMap.prodMap B.toLinearMap).comp
 94152            (WithLp.linearEquiv 2 ℂ (E × F)).toLinearMap))
 94153      norm_map' := fun x => by
 94154        set y := (((WithLp.linearEquiv 2 ℂ (E' × F')).symm.toLinearMap.comp
 94155          ((A.toLinearMap.prodMap B.toLinearMap).comp
 94156            (WithLp.linearEquiv 2 ℂ (E × F)).toLinearMap))) x with hy
 94157        have hfst : (WithLp.ofLp y).1 = A (WithLp.ofLp x).1 := rfl
 94158        have hsnd : (WithLp.ofLp y).2 = B (WithLp.ofLp x).2 := rfl
 94159        have hinner : (inner ℂ y y : ℂ) = inner ℂ x x := by
 94160          rw [WithLp.prod_inner_apply, WithLp.prod_inner_apply, hfst, hsnd,
 94161            A.inner_map_map, B.inner_map_map]
 94162        have hsq : ‖y‖ ^ 2 = ‖x‖ ^ 2 := by
 94163          rw [inner_self_eq_norm_sq_to_K (𝕜 := ℂ),
 94164            inner_self_eq_norm_sq_to_K (𝕜 := ℂ)] at hinner
 94165          exact_mod_cast hinner
 94166        calc ‖y‖ = Real.sqrt (‖y‖ ^ 2) := (Real.sqrt_sq (norm_nonneg _)).symm
 94167          _ = Real.sqrt (‖x‖ ^ 2) := by rw [hsq]
 94168          _ = ‖x‖ := Real.sqrt_sq (norm_nonneg _) }
 94169  
 94170  theorem prodL2MapLI_fst (A : E →ₗᵢ[ℂ] E') (B : F →ₗᵢ[ℂ] F')
 94171      (x : WithLp 2 (E × F)) :
 94172      WithLp.fst (prodL2MapLI A B x) = A (WithLp.fst x) := rfl
 94173  
 94174  end ProdMaps
 94175  
 94176  /-! ## C — a fibra fundida -/
 94177  
 94178  /-- a fibra FUNDIDA: cauda (isotonia) × L²(ℝ⁴) (representação). -/
 94179  abbrev fusedFiber (O : PoinRegion) : Type :=
 94180    WithLp 2 ((tailSub O.2) × SpacetimeL2)
 94181  
 94182  theorem fused_ext {O : PoinRegion} {x y : fusedFiber O}
 94183      (h1 : WithLp.fst x = WithLp.fst y) (h2 : WithLp.snd x = WithLp.snd y) :
 94184      x = y := by
 94185    apply (WithLp.equiv 2 _).injective
 94186    exact Prod.ext h1 h2
 94187  
 94188  theorem fusedFiber_not_finiteDimensional (O : PoinRegion) :
 94189      ¬ FiniteDimensional ℂ (fusedFiber O) := by
 94190    intro h
 94191    have hsurj : Function.Surjective
 94192        ((WithLp.fstL 2 ℂ (tailSub O.2) SpacetimeL2)) := by
 94193      intro a
 94194      exact ⟨WithLp.toLp 2 (a, 0), rfl⟩
 94195    have hf : FiniteDimensional ℂ (tailSub O.2) :=
 94196      Module.Finite.of_surjective
 94197        ((WithLp.fstL 2 ℂ (tailSub O.2) SpacetimeL2).toLinearMap) hsurj
 94198    exact tailSub_not_finiteDimensional O.2 hf
 94199  
 94200  /-! ## D — a rede fundida -/
 94201  
 94202  /-- [KERNEL] ★★ A REDE FUNDIDA: Poincaré nas regiões; nas fibras a
 94203      paridade flipa a cauda E U(g) age na componente L² — a fusão. -/
 94204  @[reducible] def theFusedNet :
 94205      PhysicalNetData PoinRegion poinLe fusedFiber (fun O => tailSub O.2) where
 94206    net :=
 94207      { locks := fun O =>
 94208          (tailLock O.2).comp (WithLp.fstL 2 ℂ (tailSub O.2) SpacetimeL2)
 94209        internal := fun O s =>
 94210          prodL2CongrLI (lockFlow (tailLock O.2) (tailLock_selfadjoint O.2) s)
 94211            (LinearIsometryEquiv.refl ℂ SpacetimeL2)
 94212        internalW := fun O s =>
 94213          (lockFlow (tailLock O.2) (tailLock_selfadjoint O.2) s).toLinearIsometry
 94214        internal_intertwines := fun O s x =>
 94215          lockFlow_commutes (tailLock O.2) (tailLock_selfadjoint O.2) s
 94216            (WithLp.fst x)
 94217        G := PoincareGroup
 94218        act := poinAct
 94219        external := fun g O =>
 94220          prodL2CongrLI
 94221            (if g.lor.1.det = 1 then LinearIsometryEquiv.refl ℂ _
 94222             else tailFlip O.2)
 94223            (regularRepEquiv g)
 94224        externalW := fun g O =>
 94225          if g.lor.1.det = 1 then
 94226            (LinearIsometryEquiv.refl ℂ _).toLinearIsometry
 94227          else (tailFlip O.2).toLinearIsometry
 94228        external_intertwines := fun g O x => by
 94229          by_cases hdet : g.lor.1.det = 1
 94230          · simp only [hdet, if_pos]
 94231            exact Subtype.ext rfl
 94232          · simp only [hdet, if_neg, not_false_iff]
 94233            exact Subtype.ext (by
 94234              show eraseFirst (theFlip ((WithLp.fst x : tailSub O.2) : ellTwo))
 94235                = theFlip (eraseFirst ((WithLp.fst x : tailSub O.2) : ellTwo))
 94236              calc eraseFirst (theFlip ((WithLp.fst x : tailSub O.2) : ellTwo))
 94237                  = (eraseFirst * theFlip) ((WithLp.fst x : tailSub O.2) : ellTwo) := rfl
 94238                _ = (theFlip * eraseFirst) ((WithLp.fst x : tailSub O.2) : ellTwo) := by
 94239                    rw [theFlip_comm_eraseFirst]
````
