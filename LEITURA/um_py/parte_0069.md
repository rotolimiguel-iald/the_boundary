<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 69 de 484 · reading edition, part 69 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 89.249 a 90.928 do um.py; bytes [5552809, 5621021) da fonte (o original exato desta faixa: `curl -L -r 5552809-5621020 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0068.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0070.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0069.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 89249      rw [benchDiracPMap_apply, eraseFirst_apply, hP, sub_zero]
 89250    rw [hDx, one_mul]
 89251  
 89252  /-- [KERNEL] ★★ O HABITANTE DO TIPO v1: `UnboundedDiracData ellTwo` tem
 89253      termo — com gap 1 = ω(I) e kernel = o átomo do Nome. (A sonda: o
 89254      tipo não exigiu ilimitação.) -/
 89255  def theBenchDirac : UnboundedDiracData ellTwo where
 89256    D := benchDiracPMap
 89257    selfadjoint := benchDiracPMap_selfadjoint
 89258    gap := 1
 89259    gap_pos := one_pos
 89260    ker_witness :=
 89261      ⟨⟨firstInscription, firstInscription_mem_benchDomain⟩,
 89262        inscriptions_orthonormal.ne_zero 0,
 89263        by rw [benchDiracPMap_apply]; exact eraseFirst_kills_first⟩
 89264    quad_gap := benchDirac_quad_gap
 89265  
 89266  /-- [KERNEL] ★ o canto do Dirac de bancada é o kernel do v95:
 89267      kerSub = ker(1−P₀) = o átomo do Nome. -/
 89268  theorem benchDirac_kerSub : theBenchDirac.kerSub = eraseFirst.ker := by
 89269    show ((LinearMap.ker ((↑eraseFirst : ellTwo →ₗ[ℂ] ellTwo).comp
 89270        (⊤ : Submodule ℂ ellTwo).subtype)).map
 89271        (⊤ : Submodule ℂ ellTwo).subtype) = eraseFirst.ker
 89272    rw [LinearMap.ker_comp, Submodule.map_comap_subtype, top_inf_eq]
 89273  
 89274  theorem dimOrTop_firstAtom : dimOrTop ℂ firstAtom = 1 := by
 89275    have h : dimOrTop ℂ firstAtom = (Module.finrank ℂ firstAtom : ℝ≥0∞) :=
 89276      dimOrTop_of_finite ℂ inferInstance
 89277    have h2 : Module.finrank ℂ firstAtom = 1 := by
 89278      unfold firstAtom
 89279      exact finrank_span_singleton (inscriptions_orthonormal.ne_zero 0)
 89280    rw [h, h2, Nat.cast_one]
 89281  
 89282  theorem benchDirac_corner_pos : 0 < dimOrTop ℂ theBenchDirac.kerSub := by
 89283    rw [benchDirac_kerSub, ker_eraseFirst, dimOrTop_firstAtom]
 89284    exact zero_lt_one
 89285  
 89286  theorem benchDirac_corner_finite : dimOrTop ℂ theBenchDirac.kerSub < ⊤ := by
 89287    rw [benchDirac_kerSub, ker_eraseFirst, dimOrTop_firstAtom]
 89288    exact ENNReal.one_lt_top
 89289  
 89290  /-! ## B — o frame constante (a face plana habita SmoothFrameData) -/
 89291  
 89292  /-- o frame constante 1: suave, det = 1 invertível. -/
 89293  def theConstantFrame : SmoothFrameData where
 89294    E := fun _ => (1 : Matrix (Fin 4) (Fin 4) ℝ)
 89295    smooth := fun _ _ => contDiff_const
 89296    det_unit := fun _ => by rw [Matrix.det_one]; exact isUnit_one
 89297  
 89298  /-! ## C — O CERTIFICADO DE BANCADA (nome NÃO-reservado, de propósito) -/
 89299  
 89300  /-- [KERNEL] ★★★ O CERTIFICADO v1 HABITADO EM BANCADA: rede v101 +
 89301      Dirac de bancada + canto τ=1 em morada ∞-dim + frame constante.
 89302      O NOME NÃO É RESERVADO — o gate não lê este termo; o que este termo
 89303      PROVA é que a letra do tipo v1 não força o espírito (e por isso o
 89304      gate REAPONTA para o tipo forte). -/
 89305  def theBenchCertificate : QGClosureCertificate where
 89306    Region := ℕ
 89307    leR := (· ≤ ·)
 89308    H := fun n => fiber n
 89309    W := fun n => fiber n
 89310    core := theIsotoneNet
 89311    ℍ := ellTwo
 89312    dirac := theBenchDirac
 89313    home_infinite := ellTwo_not_finiteDimensional
 89314    corner_pos := benchDirac_corner_pos
 89315    corner_finite := benchDirac_corner_finite
 89316    frame := theConstantFrame
 89317    coframe_parallel := by
 89318      intro x i j
 89319      have h : (fun y : Fin 4 → ℝ =>
 89320          ((theConstantFrame.E y)⁻¹ : Matrix (Fin 4) (Fin 4) ℝ) i j)
 89321          = fun _ => ((1 : Matrix (Fin 4) (Fin 4) ℝ)⁻¹) i j := rfl
 89322      rw [h]
 89323      exact fderiv_const_apply _
 89324  
 89325  /-! ## D — o ENDURECIMENTO: os tipos que a bancada NÃO alimenta -/
 89326  
 89327  /-- [DATA — o alvo FORTE] o Dirac GENUINAMENTE ilimitado: o tipo v1
 89328      MAIS a ilimitação exigida (nenhuma cota C serve). -/
 89329  structure GenuinelyUnboundedDiracData (ℍ : Type) [NormedAddCommGroup ℍ]
 89330      [InnerProductSpace ℂ ℍ] [CompleteSpace ℍ]
 89331      extends UnboundedDiracData ℍ where
 89332    unbounded : ¬ ∃ C : ℝ, ∀ x : D.domain, ‖D x‖ ≤ C * ‖(x : ℍ)‖
 89333  
 89334  /-- [DATA — O CERTIFICADO FORTE] o v1 endurecido: alguma fibra ∞-dim
 89335      (`core_infinite`), Dirac genuinamente ILIMITADO, e frame
 89336      NÃO-CONSTANTE. O `coframe_parallel` do v1 CAI: em ℝ⁴ conexo ele
 89337      forçava coframe constante (a face plana) — curvatura e covariância
 89338      pertencem ao v2. Os nomes de gate `qgStrongCertificate_*` ficam
 89339      RESERVADOS para termos construídos DESTE tipo. -/
 89340  structure QGClosureCertificateStrong where
 89341    Region : Type
 89342    leR : Region → Region → Prop
 89343    H : Region → Type
 89344    W : Region → Type
 89345    [instH₁ : ∀ O, NormedAddCommGroup (H O)]
 89346    [instH₂ : ∀ O, InnerProductSpace ℂ (H O)]
 89347    [instH₃ : ∀ O, CompleteSpace (H O)]
 89348    [instW₁ : ∀ O, NormedAddCommGroup (W O)]
 89349    [instW₂ : ∀ O, NormedSpace ℂ (W O)]
 89350    core : PhysicalNetData Region leR H W
 89351    core_infinite : ∃ O : Region, ¬ FiniteDimensional ℂ (H O)
 89352    ℍ : Type
 89353    [instD₁ : NormedAddCommGroup ℍ]
 89354    [instD₂ : InnerProductSpace ℂ ℍ]
 89355    [instD₃ : CompleteSpace ℍ]
 89356    dirac : GenuinelyUnboundedDiracData ℍ
 89357    home_infinite : ¬ FiniteDimensional ℂ ℍ
 89358    corner_pos : 0 < dimOrTop ℂ dirac.toUnboundedDiracData.kerSub
 89359    corner_finite : dimOrTop ℂ dirac.toUnboundedDiracData.kerSub < ⊤
 89360    frame : SmoothFrameData
 89361    frame_nonconstant : ∃ x y : Fin 4 → ℝ, frame.E x ≠ frame.E y
 89362  
 89363  /-! ## E — os probes: a bancada NÃO alimenta o forte (os dentes) -/
 89364  
 89365  /-- [KERNEL] ★ o Dirac de bancada é LIMITADO (C = ‖T‖ serve): o tipo v1
 89366      não o excluiu — o forte o exclui. -/
 89367  theorem benchDirac_is_bounded :
 89368      ∃ C : ℝ, ∀ x : theBenchDirac.D.domain,
 89369        ‖theBenchDirac.D x‖ ≤ C * ‖(x : ellTwo)‖ := by
 89370    refine ⟨‖eraseFirst‖, fun x => ?_⟩
 89371    show ‖benchDiracPMap x‖ ≤ ‖eraseFirst‖ * ‖(x : ellTwo)‖
 89372    rw [benchDiracPMap_apply]
 89373    exact eraseFirst.le_opNorm _
 89374  
 89375  /-- [KERNEL] ★ A BANCADA NÃO ALIMENTA O FORTE: nenhum habitante do tipo
 89376      genuinamente ilimitado tem o Dirac de bancada por baixo. -/
 89377  theorem bench_cannot_feed_strong :
 89378      ¬ ∃ g : GenuinelyUnboundedDiracData ellTwo,
 89379        g.toUnboundedDiracData = theBenchDirac := by
 89380    rintro ⟨g, hg⟩
 89381    apply g.unbounded
 89382    rw [hg]
 89383    exact benchDirac_is_bounded
 89384  
 89385  /-- [KERNEL] ★ as fibras da rede v101 são TODAS finito-dim: a rede de
 89386      bancada NÃO testemunha `core_infinite`. -/
 89387  theorem isotone_cannot_feed_strong_core :
 89388      ¬ ∃ O : ℕ, ¬ FiniteDimensional ℂ (fiber O) := by
 89389    rintro ⟨O, hO⟩
 89390    exact hO (fiber_fd O)
 89391  
 89392  /-- [KERNEL — probe PURO] o frame constante não testemunha
 89393      `frame_nonconstant`. -/
 89394  theorem constant_cannot_feed_strong_frame :
 89395      ¬ ∃ x y : Fin 4 → ℝ, theConstantFrame.E x ≠ theConstantFrame.E y := by
 89396    rintro ⟨x, y, hxy⟩
 89397    exact hxy rfl
 89398  
 89399  end
 89400  
 89401  end TGLExt
 89402  ''',
 89403      "TGLExt/StrongFrame.lean":
 89404  r'''import TGLExt.BenchCertificate
 89405  
 89406  set_option autoImplicit false
 89407  set_option linter.unusedSectionVars false
 89408  set_option maxHeartbeats 1000000
 89409  
 89410  /-!
 89411  # O FRAME CURVO: a primeira face FORTE alimentada
 89412    [TGLExt — v104, o incremento 21 do programa SemifiniteAnalysis]
 89413  
 89414  O v103 endureceu o certificado e provou que a bancada não o alimenta.
 89415  Esta pedra alimenta a PRIMEIRA das três faces fortes — o frame:
 89416  
 89417  * `theCurvedFrame : SmoothFrameData` — E(x) = diag(1+x₀², 1, 1, 1):
 89418    suave (C^∞, polinomial em cada entrada), det = 1+x₀² invertível em
 89419    TODA PARTE (1+x₀² ≥ 1 > 0 — nunca zero, sem hipótese);
 89420  * ★ `curvedFrame_nonconstant` — E NÃO é constante (x₀=1 vs x₀=0
 89421    distinguem a entrada (0,0): 2 ≠ 1): o dente `frame_nonconstant` do
 89422    tipo FORTE está SATISFEITO por este termo — a primeira das três
 89423    faces fortes tem habitante;
 89424  * ★ `curvedFrame_det_everywhere` — o determinante é unidade em TODO
 89425    ponto (eco explícito do campo, para a escada).
 89426  
 89427  HONESTIDADE: alimentar a face do frame NÃO constrói o certificado
 89428  forte — faltam as DUAS faces duras (Dirac genuinamente ILIMITADO;
 89429  fibra ∞-dim na rede) e toda a metade v2 (curvatura como estrutura,
 89430  covariância, III₁). Nenhum nome reservado é usado; nenhuma flag de
 89431  gate se move.
 89432  
 89433  β jamais literal. Sem sorry, sem axiom.
 89434  -/
 89435  
 89436  namespace TGLExt
 89437  
 89438  noncomputable section
 89439  
 89440  /-- a função-perfil da entrada (0,0): 1 + x₀². -/
 89441  def profileFn (x : Fin 4 → ℝ) : ℝ := 1 + (x 0) ^ 2
 89442  
 89443  theorem profileFn_smooth : ContDiff ℝ (⊤ : ℕ∞) profileFn := by
 89444    unfold profileFn
 89445    exact contDiff_const.add ((contDiff_apply ℝ ℝ 0).pow 2)
 89446  
 89447  theorem profileFn_pos (x : Fin 4 → ℝ) : 0 < profileFn x := by
 89448    unfold profileFn
 89449    positivity
 89450  
 89451  /-- O FRAME CURVO: E(x) = diag(1+x₀², 1, 1, 1). -/
 89452  def theCurvedFrame : SmoothFrameData where
 89453    E := fun x => Matrix.diagonal (fun i => if i = 0 then profileFn x else 1)
 89454    smooth := by
 89455      intro i j
 89456      by_cases hij : i = j
 89457      · subst hij
 89458        by_cases hi : i = 0
 89459        · subst hi
 89460          have h : (fun x => Matrix.diagonal
 89461              (fun k : Fin 4 => if k = 0 then profileFn x else 1) 0 0)
 89462              = profileFn := by
 89463            funext x
 89464            simp [Matrix.diagonal_apply]
 89465          rw [h]
 89466          exact profileFn_smooth
 89467        · have h : (fun x => Matrix.diagonal
 89468              (fun k : Fin 4 => if k = 0 then profileFn x else 1) i i)
 89469              = fun _ => (1 : ℝ) := by
 89470            funext x
 89471            simp [Matrix.diagonal_apply, hi]
 89472          rw [h]
 89473          exact contDiff_const
 89474      · have h : (fun x => Matrix.diagonal
 89475            (fun k : Fin 4 => if k = 0 then profileFn x else 1) i j)
 89476            = fun _ => (0 : ℝ) := by
 89477          funext x
 89478          simp [Matrix.diagonal_apply, hij]
 89479        rw [h]
 89480        exact contDiff_const
 89481    det_unit := fun x => by
 89482      have h : (Matrix.diagonal
 89483          (fun i : Fin 4 => if i = 0 then profileFn x else 1)).det
 89484          = profileFn x := by
 89485        rw [Matrix.det_diagonal, Fin.prod_univ_four]
 89486        simp
 89487      rw [h]
 89488      exact isUnit_iff_ne_zero.mpr (ne_of_gt (profileFn_pos x))
 89489  
 89490  theorem curvedFrame_E_apply (x : Fin 4 → ℝ) :
 89491      theCurvedFrame.E x
 89492        = Matrix.diagonal (fun i => if i = 0 then profileFn x else 1) := rfl
 89493  
 89494  /-- [KERNEL] ★ O DENTE SATISFEITO: o frame curvo NÃO é constante —
 89495      a primeira das três faces do tipo FORTE tem habitante. -/
 89496  theorem curvedFrame_nonconstant :
 89497      ∃ x y : Fin 4 → ℝ, theCurvedFrame.E x ≠ theCurvedFrame.E y := by
 89498    refine ⟨(fun _ => 1), (fun _ => 0), fun h => ?_⟩
 89499    have h00 := congrArg (fun M : Matrix (Fin 4) (Fin 4) ℝ => M 0 0) h
 89500    rw [curvedFrame_E_apply, curvedFrame_E_apply] at h00
 89501    simp only [Matrix.diagonal_apply, if_pos rfl] at h00
 89502    unfold profileFn at h00
 89503    norm_num at h00
 89504  
 89505  /-- [KERNEL] ★ o eco explícito: det(E(x)) é unidade em TODO ponto. -/
 89506  theorem curvedFrame_det_everywhere :
 89507      ∀ x : Fin 4 → ℝ, IsUnit (theCurvedFrame.E x).det :=
 89508    theCurvedFrame.det_unit
 89509  
 89510  end
 89511  
 89512  end TGLExt
 89513  ''',
 89514      "TGLExt/WitnessV2.lean":
 89515  r'''import TGLExt.StrongFrame
 89516  
 89517  set_option autoImplicit false
 89518  set_option linter.unusedSectionVars false
 89519  set_option maxHeartbeats 1000000
 89520  
 89521  /-!
 89522  # A TESTEMUNHA AQFT COMPLETA: o contrato tipado da metade v2
 89523    [TGLExt — v104, o incremento 22 do programa SemifiniteAnalysis]
 89524  
 89525  A MAIOR LACUNA MATEMÁTICA DA TGL, bem-posta: o nome reservado
 89526  `qgClosureCertificateV2` (a testemunha canônica do transporte de
 89527  fronteira) nunca teve um TIPO. Esta pedra o dá — `FullWitnessData`,
 89528  o contrato MÁXIMO tipável na mathlib de hoje:
 89529  
 89530  * a base é o certificado FORTE (v103: Dirac genuinamente ilimitado,
 89531    fibra ∞-dim, frame não-constante);
 89532  * a AÇÃO EXTERNA vira AÇÃO GEOMÉTRICA DE GRUPO: lei de grupo
 89533    (`act_one`, `act_mul`), monotonia nas regiões (`act_mono`),
 89534    NÃO-TRIVIALIDADE geométrica (`geometric_nontrivial` — mata a ação
 89535    constante do v101, POR TEOREMA: `isotone_cannot_feed_witness_geometry`);
 89536  * o QUADRADO DE COVARIÂNCIA (`covariant_inclusions`):
 89537    U_g ∘ ι_{O₁→O₂} = ι_{gO₁→gO₂} ∘ U_g — a rede é covariante;
 89538  * a LEI DO FLUXO por região (`flow_law`, v102 elevado a exigência):
 89539    σ_{s+t} = σ_s ∘ σ_t — o transporte modular é a família com lei.
 89540  
 89541  O QUE AINDA NÃO É TIPÁVEL (nomeado, SEM VÉU — é o programa):
 89542  fator III₁ das álgebras locais (teoria modular de vN ausente na
 89543  mathlib), afiliação semifinita, H3 DERIVADO da dinâmica, spin-2
 89544  contínuo, e a identificação de G com o grupo de Poincaré. A
 89545  TESTEMUNHA EXISTE NA MATEMÁTICA [KNOWN]: o campo escalar livre
 89546  satisfaz TUDO isto (Bisognano–Wichmann; Araki) — o que falta é a
 89547  FORMALIZAÇÃO, não a existência. O nome `qgClosureCertificateV2`
 89548  segue RESERVADO: só será construído quando o tipo capturar o
 89549  espírito inteiro (a lição do v103 vale uma escada acima).
 89550  
 89551  ★ `strongFromWitness` — toda testemunha completa REDUZ ao
 89552  certificado forte (a ponte de tipos);
 89553  ★ `constant_action_cannot_witness` / `isotone_cannot_feed_witness_geometry`
 89554  — os dentes: a ação constante e o habitante v101 NÃO testemunham.
 89555  
 89556  β jamais literal. Sem sorry, sem axiom.
 89557  -/
 89558  
 89559  namespace TGLExt
 89560  
 89561  noncomputable section
 89562  
 89563  /-- [DATA — O CONTRATO DA TESTEMUNHA COMPLETA, metade tipável] a rede
 89564      FORTE com ação geométrica de grupo, covariância das inclusões e lei
 89565      do fluxo. A metade não-tipável (III₁, afiliação, H3 derivado,
 89566      spin-2 contínuo, Poincaré) está nomeada no cabeçalho e NÃO é
 89567      substituída por proxies falsos. -/
 89568  structure FullWitnessData extends QGClosureCertificateStrong where
 89569    [instG : Group core.net.G]
 89570    act_one : ∀ O, core.net.act 1 O = O
 89571    act_mul : ∀ g h O,
 89572      core.net.act (g * h) O = core.net.act g (core.net.act h O)
 89573    act_mono : ∀ (g : core.net.G) {O₁ O₂ : Region},
 89574      leR O₁ O₂ → leR (core.net.act g O₁) (core.net.act g O₂)
 89575    geometric_nontrivial : ∃ (g : core.net.G) (O : Region),
 89576      core.net.act g O ≠ O
 89577    flow_law : ∀ (O : Region) (s t : ℝ) (x : H O),
 89578      core.net.internal O (s + t) x
 89579        = core.net.internal O s (core.net.internal O t x)
 89580    covariant_inclusions : ∀ (g : core.net.G)
 89581        {O₁ O₂ : Region} (hle : leR O₁ O₂) (x : H O₁),
 89582      core.net.external g O₂ (core.net.incl hle x)
 89583        = core.net.incl (act_mono g hle) (core.net.external g O₁ x)
 89584  
 89585  /-- [KERNEL] ★ A PONTE DE TIPOS: toda testemunha completa reduz ao
 89586      certificado forte — o v2 CONTÉM o v1 endurecido. -/
 89587  def strongFromWitness (w : FullWitnessData) : QGClosureCertificateStrong :=
 89588    w.toQGClosureCertificateStrong
 89589  
 89590  /-- [KERNEL] ★ o dente abstrato: a ação CONSTANTE não testemunha
 89591      geometria (nenhum g move nenhuma região). -/
 89592  theorem constant_action_cannot_witness {Region G : Type} :
 89593      ¬ ∃ (g : G) (O : Region), (fun (_ : G) (O' : Region) => O') g O ≠ O := by
 89594    rintro ⟨g, O, h⟩
 89595    exact h rfl
 89596  
 89597  /-- [KERNEL] ★ o dente VIVO: a rede v101 age TRIVIALMENTE nas regiões
 89598      (act g O = O por definição) — theIsotoneNet NÃO testemunha
 89599      `geometric_nontrivial`. A face geométrica está genuinamente ABERTA. -/
 89600  theorem isotone_cannot_feed_witness_geometry :
 89601      ¬ ∃ (g : Bool) (n : ℕ), theIsotoneNet.net.act g n ≠ n := by
 89602    rintro ⟨g, n, h⟩
 89603    exact h rfl
 89604  
 89605  end
 89606  
 89607  end TGLExt
 89608  ''',
 89609      "TGLExt/NumberOperator.lean":
 89610  r'''import TGLExt.WitnessV2
 89611  
 89612  set_option autoImplicit false
 89613  set_option linter.unusedSectionVars false
 89614  set_option maxHeartbeats 1000000
 89615  
 89616  /-!
 89617  # O OPERADOR NÚMERO: o candidato ao Dirac genuinamente ilimitado
 89618    [TGLExt — v105, o incremento 23 do programa SemifiniteAnalysis]
 89619  
 89620  A face do CORNER forte pede um Dirac GENUINAMENTE ilimitado
 89621  (`GenuinelyUnboundedDiracData`, v103). O candidato canônico: N e_n = n·e_n
 89622  em ℓ²(ℕ,ℂ), domínio D_N = {x | Σ n²|x_n|² < ∞}. Esta pedra prova a METADE
 89623  ALCANÇÁVEL HOJE:
 89624  
 89625  * `numberDomain` — D_N como submódulo; ★ `numberDomain_dense` — D_N é
 89626    DENSO (via `lp.hasSum_single`: todo x é limite de somas finitas de
 89627    inscrições, e cada inscrição mora em D_N) — sem densidade, star(N)=N
 89628    nem faz sentido;
 89629  * `numberOp : ellTwo →ₗ.[ℂ] ellTwo` — N como operador PARCIAL genuíno
 89630    (domínio próprio, não ⊤);
 89631  * ★★ `numberOp_symmetric` — ⟪N x, y⟫ = ⟪x, N y⟫ no domínio
 89632    (`IsFormalAdjoint numberOp numberOp`, termo a termo em ℓ²);
 89633  * ★ `numberOp_kills_first` — N e₀ = 0: o átomo do Nome mora no kernel;
 89634  * ★★ `numberOp_unbounded` — NENHUMA cota C serve (‖N e_m‖ = m·‖e_m‖):
 89635    o N alimentará `GenuinelyUnboundedDiracData` ASSIM QUE star(N)=N
 89636    fechar — e o Dirac de bancada (v103) jamais poderia.
 89637  
 89638  A PAREDE RESTANTE (nomeada, sem véu): star(N) = N pede a inclusão dura
 89639  N†.domain ⊆ D_N — caracterização do domínio do adjunto por truncamento
 89640  (S_M ≤ C·√S_M ⟹ S_M ≤ C² uniforme ⟹ Σ n²|y_n|² < ∞). A mathlib não tem
 89641  auto-adjunção essencial; será construída à mão (próximas pedras).
 89642  
 89643  β jamais literal. Sem sorry, sem axiom.
 89644  -/
 89645  
 89646  namespace TGLExt
 89647  
 89648  open scoped ENNReal
 89649  
 89650  noncomputable section
 89651  
 89652  /-- a multiplicação por n nas coordenadas (a função crua). -/
 89653  def numberSeq (x : ellTwo) : ℕ → ℂ := fun n => (n : ℂ) * x n
 89654  
 89655  /-- o domínio do operador número: Σ n²|x_n|² < ∞. -/
 89656  def numberDomain : Submodule ℂ ellTwo where
 89657    carrier := {x | Memℓp (numberSeq x) 2}
 89658    zero_mem' := by
 89659      have h : numberSeq (0 : ellTwo) = 0 := by
 89660        funext n
 89661        show (n : ℂ) * (0 : ellTwo) n = 0
 89662        rw [lp.coeFn_zero]
 89663        simp
 89664      show Memℓp (numberSeq (0 : ellTwo)) 2
 89665      rw [h]
 89666      exact zero_memℓp
 89667    add_mem' := by
 89668      intro a b ha hb
 89669      have h : numberSeq (a + b) = numberSeq a + numberSeq b := by
 89670        funext n
 89671        show (n : ℂ) * (a + b) n = (n : ℂ) * a n + (n : ℂ) * b n
 89672        rw [lp.coeFn_add]
 89673        simp [mul_add]
 89674      show Memℓp (numberSeq (a + b)) 2
 89675      rw [h]
 89676      exact (ha : Memℓp (numberSeq a) 2).add hb
 89677    smul_mem' := by
 89678      intro c x hx
 89679      have h : numberSeq (c • x) = c • numberSeq x := by
 89680        funext n
 89681        show (n : ℂ) * (c • x) n = c • ((n : ℂ) * x n)
 89682        rw [lp.coeFn_smul]
 89683        simp [smul_eq_mul]
 89684        ring
 89685      show Memℓp (numberSeq (c • x)) 2
 89686      rw [h]
 89687      exact (hx : Memℓp (numberSeq x) 2).const_smul c
 89688  
 89689  theorem mem_numberDomain_iff {x : ellTwo} :
 89690      x ∈ numberDomain ↔ Memℓp (numberSeq x) 2 := Iff.rfl
 89691  
 89692  /-- N como operador PARCIALMENTE definido (o domínio é próprio). -/
 89693  def numberOp : ellTwo →ₗ.[ℂ] ellTwo where
 89694    domain := numberDomain
 89695    toFun :=
 89696      { toFun := fun x => (⟨numberSeq (x : ellTwo),
 89697          mem_numberDomain_iff.mp x.2⟩ : ellTwo)
 89698        map_add' := fun x y => by
 89699          apply Subtype.ext
 89700          funext n
 89701          show (n : ℂ) * ((x : ellTwo) + (y : ellTwo)) n
 89702            = ((n : ℂ) * (x : ellTwo) n) + ((n : ℂ) * (y : ellTwo) n)
 89703          rw [lp.coeFn_add]
 89704          simp [mul_add]
 89705        map_smul' := fun c x => by
 89706          apply Subtype.ext
 89707          funext n
 89708          show (n : ℂ) * (c • (x : ellTwo)) n = c • ((n : ℂ) * (x : ellTwo) n)
 89709          rw [lp.coeFn_smul]
 89710          simp [smul_eq_mul]
 89711          ring }
 89712  
 89713  theorem numberOp_apply (x : numberOp.domain) (n : ℕ) :
 89714      (numberOp x : ellTwo) n = (n : ℂ) * (x : ellTwo) n := rfl
 89715  
 89716  /-- [KERNEL] ★★ N É SIMÉTRICO: ⟪N x, y⟫ = ⟪x, N y⟫ para x, y no domínio
 89717      — N é adjunto formal de si mesmo (termo a termo; n é real). -/
 89718  theorem numberOp_symmetric : numberOp.IsFormalAdjoint numberOp := by
 89719    intro x y
 89720    rw [lp.inner_eq_tsum, lp.inner_eq_tsum]
 89721    apply tsum_congr
 89722    intro n
 89723    simp only [RCLike.inner_apply, numberOp_apply, map_mul]
 89724    have hconj : (starRingEnd ℂ) ((n : ℕ) : ℂ) = ((n : ℕ) : ℂ) :=
 89725      Complex.conj_natCast n
 89726    rw [hconj]
 89727    ring
 89728  
 89729  /-- [KERNEL] ★ cada inscrição mora no domínio (suporte finito). -/
 89730  theorem single_mem_numberDomain (k : ℕ) :
 89731      inscriptions k ∈ numberDomain := by
 89732    show Memℓp (numberSeq (inscriptions k)) 2
 89733    have h : numberSeq (inscriptions k) = (k : ℂ) • ⇑(inscriptions k) := by
 89734      funext n
 89735      show (n : ℂ) * (inscriptions k) n = (k : ℂ) • (inscriptions k) n
 89736      rcases eq_or_ne n k with rfl | hnk
 89737      · simp [smul_eq_mul]
 89738      · unfold inscriptions
 89739        rw [lp.single_apply_ne 2 k 1 hnk]
 89740        simp
 89741    rw [h]
 89742    exact (lp.memℓp (inscriptions k)).const_smul (k : ℂ)
 89743  
 89744  /-- [KERNEL] ★ N e₀ = 0: o átomo do Nome mora no kernel do candidato. -/
 89745  theorem numberOp_kills_first :
 89746      numberOp ⟨firstInscription, single_mem_numberDomain 0⟩ = 0 := by
 89747    apply Subtype.ext
 89748    funext n
 89749    show (n : ℂ) * firstInscription n = (0 : ellTwo) n
 89750    rw [lp.coeFn_zero]
 89751    rcases eq_or_ne n 0 with rfl | hn
 89752    · simp
 89753    · unfold firstInscription inscriptions
 89754      rw [lp.single_apply_ne 2 0 1 hn]
 89755      simp
 89756  
 89757  /-- N na inscrição m: N e_m = m·e_m (a lei espectral do candidato). -/
 89758  theorem numberOp_single (m : ℕ) :
 89759      numberOp ⟨inscriptions m, single_mem_numberDomain m⟩
 89760        = (m : ℂ) • inscriptions m := by
 89761    apply Subtype.ext
 89762    funext n
 89763    show (n : ℂ) * (inscriptions m) n = ((m : ℂ) • inscriptions m) n
 89764    rw [lp.coeFn_smul]
 89765    rcases eq_or_ne n m with rfl | hnm
 89766    · simp [smul_eq_mul]
 89767    · unfold inscriptions
 89768      rw [lp.single_apply_ne 2 m 1 hnm]
 89769      simp [Pi.single_eq_of_ne hnm]
 89770  
 89771  /-- [KERNEL] ★★ A ILIMITAÇÃO: nenhuma cota C serve — ‖N e_m‖ = m. O N
 89772      alimentará `GenuinelyUnboundedDiracData` assim que star(N)=N fechar;
 89773      o Dirac de bancada (v103) jamais poderia. -/
 89774  theorem numberOp_unbounded :
 89775      ¬ ∃ C : ℝ, ∀ x : numberOp.domain,
 89776        ‖numberOp x‖ ≤ C * ‖(x : ellTwo)‖ := by
 89777    rintro ⟨C, hC⟩
 89778    obtain ⟨m, hm⟩ := exists_nat_gt C
 89779    have hnorm := hC ⟨inscriptions m, single_mem_numberDomain m⟩
 89780    rw [numberOp_single m, norm_smul] at hnorm
 89781    have h1 : ‖inscriptions m‖ = 1 := inscriptions_orthonormal.1 m
 89782    simp only [h1, mul_one, Complex.norm_natCast] at hnorm
 89783    exact absurd hnorm (not_le.mpr hm)
 89784  
 89785  /-- [KERNEL] ★ O DOMÍNIO É DENSO: todo x ∈ ℓ² é limite das somas finitas
 89786      de inscrições (lp.hasSum_single), e cada soma finita mora em D_N —
 89787      sem isto, star(N)=N nem faria sentido. -/
 89788  theorem numberDomain_dense : Dense (numberDomain : Set ellTwo) := by
 89789    intro f
 89790    have hsum : HasSum (fun k => lp.single 2 k (f k)) f :=
 89791      lp.hasSum_single (by norm_num) f
 89792    refine mem_closure_of_tendsto hsum ?_
 89793    filter_upwards with s
 89794    refine Submodule.sum_mem numberDomain ?_
 89795    intro k _
 89796    have h : lp.single 2 k (f k) = (f k) • inscriptions k := by
 89797      apply Subtype.ext
 89798      funext n
 89799      unfold inscriptions
 89800      rw [lp.coeFn_smul]
 89801      rcases eq_or_ne n k with rfl | hnk
 89802      · simp [lp.single_apply_self, smul_eq_mul]
 89803      · rw [lp.single_apply_ne 2 k _ hnk]
 89804        simp [Pi.single_eq_of_ne hnk]
 89805    rw [h]
 89806    exact Submodule.smul_mem numberDomain (f k) (single_mem_numberDomain k)
 89807  
 89808  end
 89809  
 89810  end TGLExt
 89811  ''',
 89812      "TGLExt/NumberSelfAdjoint.lean":
 89813  r'''import TGLExt.NumberOperator
 89814  
 89815  set_option autoImplicit false
 89816  set_option linter.unusedSectionVars false
 89817  set_option maxHeartbeats 2000000
 89818  
 89819  /-!
 89820  # star(N) = N: A PAREDE ATRAVESSADA
 89821    [TGLExt — v105, o incremento 24 do programa SemifiniteAnalysis]
 89822  
 89823  A mathlib NÃO tem auto-adjunção essencial nem exemplo concreto de
 89824  operador ilimitado auto-adjunto. Esta pedra constrói O PRIMEIRO — o
 89825  operador número N do v105a, pelo argumento clássico do TRUNCAMENTO,
 89826  formalizado à mão:
 89827  
 89828  * a INCLUSÃO DURA `adjoint_domain_le` : N†.domain ⊆ D_N —
 89829    se x ↦ ⟪y, N x⟫ é contínuo (cota C), testa-se nas truncagens
 89830    x_n = Σ_{j<n} (j·y_j)·e_j: φ(x_n) = S_n e ‖x_n‖² = S_n, logo
 89831    S_n ≤ C·√S_n ⟹ S_n ≤ C² UNIFORME ⟹ Σ j²|y_j|² < ∞;
 89832  * ★★★ `numberOp_selfadjoint` — star(N) = N: com a inclusão dura,
 89833    `adjoint_apply_eq` dá a concordância (o x₀ é o próprio N y, pela
 89834    simetria v105a) e `le_adjoint` dá a outra metade — N† = N;
 89835  * a consequência imediata: ★★ `theGenuineDirac` —
 89836    `GenuinelyUnboundedDiracData ellTwo` HABITADO (N auto-adjunto +
 89837    kernel contém o Nome + gap quadrático em D_N ∩ span{e₀}^⊥ + a
 89838    ilimitação v105a): A FACE DO CORNER FORTE TEM SEU OPERADOR.
 89839  
 89840  O gap quadrático de N: ortogonal ao kernel ⟹ ‖Nx‖ ≥ ‖x‖ — mas o
 89841  kernel de N como LinearPMap pede cuidado; aqui entra a versão
 89842  honesta: ker_witness (e₀) + quad_gap com a hipótese de ortogonalidade
 89843  a TODO anulado do domínio (como o tipo v99 exige).
 89844  
 89845  β jamais literal. Sem sorry, sem axiom.
 89846  -/
 89847  
 89848  namespace TGLExt
 89849  
 89850  open scoped ENNReal
 89851  
 89852  noncomputable section
 89853  
 89854  /-! ## A — coordenadas das truncagens -/
 89855  
 89856  theorem inscriptions_apply (k j : ℕ) :
 89857      (inscriptions k) j = if j = k then 1 else 0 := by
 89858    unfold inscriptions
 89859    rcases eq_or_ne j k with rfl | hjk
 89860    · rw [lp.single_apply_self, if_pos rfl]
 89861    · rw [lp.single_apply_ne 2 k 1 hjk, if_neg hjk]
 89862  
 89863  /-- a truncagem: x_n = Σ_{j ∈ s} c_j · e_j (elemento de ℓ², suporte finito). -/
 89864  def truncation (s : Finset ℕ) (c : ℕ → ℂ) : ellTwo :=
 89865    ∑ k ∈ s, c k • inscriptions k
 89866  
 89867  theorem truncation_mem_domain (s : Finset ℕ) (c : ℕ → ℂ) :
 89868      truncation s c ∈ numberDomain := by
 89869    unfold truncation
 89870    refine Submodule.sum_mem numberDomain ?_
 89871    intro k _
 89872    exact Submodule.smul_mem numberDomain (c k) (single_mem_numberDomain k)
 89873  
 89874  theorem truncation_apply (s : Finset ℕ) (c : ℕ → ℂ) (j : ℕ) :
 89875      (truncation s c) j = if j ∈ s then c j else 0 := by
 89876    unfold truncation
 89877    have hcoe : ((∑ k ∈ s, c k • inscriptions k : ellTwo) : ℕ → ℂ) j
 89878        = ∑ k ∈ s, (c k • inscriptions k : ellTwo) j := by
 89879      induction s using Finset.induction_on with
 89880      | empty => simp [lp.coeFn_zero]
 89881      | insert a t ha ih =>
 89882        rw [Finset.sum_insert ha, lp.coeFn_add, Pi.add_apply, ih,
 89883          Finset.sum_insert ha]
 89884    rw [hcoe]
 89885    have hterm : ∀ k ∈ s, (c k • inscriptions k : ellTwo) j
 89886        = if j = k then c k else 0 := by
 89887      intro k _
 89888      rw [lp.coeFn_smul, Pi.smul_apply, inscriptions_apply, smul_eq_mul]
 89889      rcases eq_or_ne j k with rfl | hjk
 89890      · simp
 89891      · simp [hjk]
 89892    rw [Finset.sum_congr rfl hterm, Finset.sum_ite_eq s j c]
 89893  
 89894  /-! ## B — a soma parcial S_n e as duas identidades do truncamento -/
 89895  
 89896  /-- a soma parcial S_s = Σ_{j ∈ s} j²·‖y_j‖². -/
 89897  def partialWeight (s : Finset ℕ) (y : ellTwo) : ℝ :=
 89898    ∑ j ∈ s, (j : ℝ) ^ 2 * ‖y j‖ ^ 2
 89899  
 89900  theorem partialWeight_nonneg (s : Finset ℕ) (y : ellTwo) :
 89901      0 ≤ partialWeight s y := by
 89902    unfold partialWeight
 89903    refine Finset.sum_nonneg ?_
 89904    intro j _
 89905    positivity
 89906  
 89907  /-- a truncagem canônica de y: coeficientes c_j = j·y_j. -/
 89908  def yTrunc (s : Finset ℕ) (y : ellTwo) : ellTwo :=
 89909    truncation s (fun j => (j : ℂ) * y j)
 89910  
 89911  theorem yTrunc_apply (s : Finset ℕ) (y : ellTwo) (j : ℕ) :
 89912      (yTrunc s y) j = if j ∈ s then (j : ℂ) * y j else 0 :=
 89913    truncation_apply s _ j
 89914  
 89915  theorem yTrunc_mem (s : Finset ℕ) (y : ellTwo) :
 89916      yTrunc s y ∈ numberDomain :=
 89917    truncation_mem_domain s _
 89918  
 89919  /-- IDENTIDADE 1: ⟪y, N (x_s)⟫ = S_s (a leitura do truncamento é a
 89920      soma parcial — real e não-negativa). -/
 89921  theorem inner_number_yTrunc (s : Finset ℕ) (y : ellTwo) :
 89922      inner ℂ y (numberOp ⟨yTrunc s y, yTrunc_mem s y⟩)
 89923        = ((partialWeight s y : ℝ) : ℂ) := by
 89924    rw [lp.inner_eq_tsum]
 89925    have hsupp : ∀ j ∉ s,
 89926        inner ℂ (y j) ((numberOp ⟨yTrunc s y, yTrunc_mem s y⟩ : ellTwo) j) = 0 := by
 89927      intro j hj
 89928      rw [numberOp_apply, yTrunc_apply, if_neg hj]
 89929      simp
 89930    rw [tsum_eq_sum hsupp]
 89931    unfold partialWeight
 89932    rw [Complex.ofReal_sum]
 89933    refine Finset.sum_congr rfl ?_
 89934    intro j hj
 89935    rw [RCLike.inner_apply, numberOp_apply, yTrunc_apply, if_pos hj]
 89936    have hc : (j : ℂ) * ((j : ℂ) * y j) * (starRingEnd ℂ) (y j)
 89937        = ((j : ℂ) * (j : ℂ)) * (y j * (starRingEnd ℂ) (y j)) := by ring
 89938    rw [hc, Complex.mul_conj, Complex.normSq_eq_norm_sq]
 89939    push_cast
 89940    ring
 89941  
 89942  /-- IDENTIDADE 2: ‖x_s‖² = S_s (a norma do truncamento é a mesma soma). -/
 89943  theorem norm_sq_yTrunc (s : Finset ℕ) (y : ellTwo) :
 89944      ‖yTrunc s y‖ ^ 2 = partialWeight s y := by
 89945    have h2 : (0 : ℝ) < (2 : ℝ≥0∞).toReal := by norm_num
 89946    have hnorm := lp.norm_rpow_eq_tsum h2 (yTrunc s y)
 89947    have htoReal : (2 : ℝ≥0∞).toReal = 2 := by norm_num
 89948    rw [htoReal] at hnorm
 89949    have hsupp : ∀ j ∉ s, ‖(yTrunc s y) j‖ ^ (2 : ℝ) = 0 := by
 89950      intro j hj
 89951      rw [yTrunc_apply, if_neg hj]
 89952      simp
 89953    rw [tsum_eq_sum hsupp] at hnorm
 89954    have hterm : ∀ j ∈ s, ‖(yTrunc s y) j‖ ^ (2 : ℝ)
 89955        = (j : ℝ) ^ 2 * ‖y j‖ ^ 2 := by
 89956      intro j hj
 89957      rw [yTrunc_apply, if_pos hj, Real.rpow_two, norm_mul,
 89958        Complex.norm_natCast, mul_pow]
 89959    rw [Finset.sum_congr rfl hterm] at hnorm
 89960    calc ‖yTrunc s y‖ ^ 2 = ‖yTrunc s y‖ ^ (2 : ℝ) := (Real.rpow_two _).symm
 89961      _ = partialWeight s y := hnorm
 89962  
 89963  /-! ## C — A INCLUSÃO DURA: N†.domain ⊆ D_N -/
 89964  
 89965  theorem adjoint_domain_le :
 89966      (LinearPMap.adjoint numberOp).domain ≤ numberOp.domain := by
 89967    intro y hy
 89968    -- a continuidade do funcional x ↦ ⟪y, N x⟫ dá a cota C
 89969    rw [LinearPMap.mem_adjoint_domain_iff] at hy
 89970    set φ : numberOp.domain →L[ℂ] ℂ :=
 89971      ⟨(innerₛₗ ℂ y).comp numberOp.toFun, hy⟩ with hφ
 89972    obtain ⟨C, hC0, hC⟩ := φ.bound
 89973    -- a cota uniforme das somas parciais: S_s ≤ C²
 89974    have hS : ∀ s : Finset ℕ, partialWeight s y ≤ C ^ 2 := by
 89975      intro s
 89976      have hx : φ ⟨yTrunc s y, yTrunc_mem s y⟩
 89977          = ((partialWeight s y : ℝ) : ℂ) := inner_number_yTrunc s y
 89978      have hb := hC ⟨yTrunc s y, yTrunc_mem s y⟩
 89979      rw [hx] at hb
 89980      have hnb : ‖((partialWeight s y : ℝ) : ℂ)‖ = partialWeight s y := by
 89981        rw [Complex.norm_real]
 89982        exact abs_of_nonneg (partialWeight_nonneg s y)
 89983      rw [hnb] at hb
 89984      -- hb : S_s ≤ C * ‖x_s‖ ; e ‖x_s‖² = S_s
 89985      have hn2 : ‖(⟨yTrunc s y, yTrunc_mem s y⟩ : numberOp.domain)‖ ^ 2
 89986          = partialWeight s y := norm_sq_yTrunc s y
 89987      set B : ℝ := ‖(⟨yTrunc s y, yTrunc_mem s y⟩ : numberOp.domain)‖ with hB
 89988      have hBnn : 0 ≤ B := norm_nonneg _
 89989      nlinarith [sq_nonneg (B - C)]
 89990    -- somabilidade de j²‖y_j‖² pelas somas parciais uniformes
 89991    have hsummable : Summable (fun j : ℕ => (j : ℝ) ^ 2 * ‖y j‖ ^ 2) := by
 89992      refine summable_of_sum_range_le (c := C ^ 2) ?_ ?_
 89993      · intro j
 89994        positivity
 89995      · intro n
 89996        exact hS (Finset.range n)
 89997    -- Memℓp da sequência n·y_n
 89998    show Memℓp (numberSeq y) 2
 89999    have h2 : (0 : ℝ) < (2 : ℝ≥0∞).toReal := by norm_num
 90000    refine memℓp_gen ?_
 90001    have hcong : (fun j : ℕ => ‖numberSeq y j‖ ^ (2 : ℝ≥0∞).toReal)
 90002        = fun j : ℕ => (j : ℝ) ^ 2 * ‖y j‖ ^ 2 := by
 90003      funext j
 90004      have htoReal : (2 : ℝ≥0∞).toReal = 2 := by norm_num
 90005      rw [htoReal]
 90006      show ‖(j : ℂ) * y j‖ ^ (2 : ℝ) = (j : ℝ) ^ 2 * ‖y j‖ ^ 2
 90007      rw [Real.rpow_two, norm_mul, Complex.norm_natCast, mul_pow]
 90008    rw [hcong]
 90009    exact hsummable
 90010  
 90011  /-! ## D — star(N) = N: o primeiro auto-adjunto ILIMITADO do kernel -/
 90012  
 90013  /-- [KERNEL] ★★★ star(N) = N — a mathlib não tinha NENHUM exemplo
 90014      concreto de operador ilimitado auto-adjunto; agora o canônico tem
 90015      o seu, e ele carrega o Nome no kernel. -/
 90016  theorem numberOp_selfadjoint : IsSelfAdjoint numberOp := by
 90017    rw [LinearPMap.isSelfAdjoint_def]
 90018    apply le_antisymm
 90019    · exact ⟨adjoint_domain_le, fun x z hxz =>
 90020        LinearPMap.adjoint_apply_eq numberDomain_dense x
 90021          (fun w => by rw [hxz]; exact numberOp_symmetric z w)⟩
 90022    · exact numberOp_symmetric.le_adjoint numberDomain_dense
 90023  
 90024  /-! ## E — o gap quadrático e o HABITANTE GENUÍNO -/
 90025  
 90026  theorem numberOp_quad_gap (x : numberOp.domain)
 90027      (h : ∀ z : numberOp.domain, numberOp z = 0 →
 90028        inner ℂ (z : ellTwo) (x : ellTwo) = 0) :
 90029      (1 : ℝ) * ‖(x : ellTwo)‖ ≤ ‖numberOp x‖ := by
 90030    -- da ortogonalidade a e₀ (que é anulado): x₀ = 0 ⟹ ‖x‖² = Σ_{j≥1}‖x_j‖²
 90031    have h0 : inner ℂ (firstInscription : ellTwo) (x : ellTwo) = 0 :=
 90032      h ⟨firstInscription, single_mem_numberDomain 0⟩ numberOp_kills_first
 90033    have hx0 : (x : ellTwo) 0 = 0 := by
 90034      have hinner : inner ℂ (firstInscription : ellTwo) (x : ellTwo)
 90035          = (x : ellTwo) 0 := by
 90036        rw [lp.inner_eq_tsum]
 90037        have hsupp : ∀ j ≠ (0 : ℕ),
 90038            inner ℂ (firstInscription j) ((x : ellTwo) j) = 0 := by
 90039          intro j hj
 90040          unfold firstInscription
 90041          rw [inscriptions_apply, if_neg hj]
 90042          simp
 90043        rw [tsum_eq_single 0 hsupp]
 90044        unfold firstInscription
 90045        rw [inscriptions_apply, if_pos rfl, RCLike.inner_apply, map_one, mul_one]
 90046      rw [hinner] at h0
 90047      exact h0
 90048    -- coordenada a coordenada: ‖j·x_j‖ ≥ ‖x_j‖ (j=0: x_0 = 0)
 90049    have hcoord : ∀ j : ℕ, ‖(x : ellTwo) j‖ ^ (2 : ℝ≥0∞).toReal
 90050        ≤ ‖(numberOp x : ellTwo) j‖ ^ (2 : ℝ≥0∞).toReal := by
 90051      intro j
 90052      have htoReal : (2 : ℝ≥0∞).toReal = 2 := by norm_num
 90053      rw [htoReal, Real.rpow_two, Real.rpow_two, numberOp_apply]
 90054      rcases Nat.eq_zero_or_pos j with rfl | hj
 90055      · rw [hx0]
 90056        simp
 90057      · rw [norm_mul, Complex.norm_natCast]
 90058        have h1j : (1 : ℝ) ≤ (j : ℝ) := by exact_mod_cast hj
 90059        have hjj : (1 : ℝ) ≤ (j : ℝ) ^ 2 := by nlinarith
 90060        calc ‖(x : ellTwo) j‖ ^ 2
 90061            = 1 * ‖(x : ellTwo) j‖ ^ 2 := (one_mul _).symm
 90062          _ ≤ (j : ℝ) ^ 2 * ‖(x : ellTwo) j‖ ^ 2 :=
 90063              mul_le_mul_of_nonneg_right hjj (by positivity)
 90064          _ = ((j : ℝ) * ‖(x : ellTwo) j‖) ^ 2 := by ring
 90065    -- soma: ‖x‖² ≤ ‖Nx‖²  ⟹  ‖x‖ ≤ ‖Nx‖
 90066    have h2 : (0 : ℝ) < (2 : ℝ≥0∞).toReal := by norm_num
 90067    have hnx := lp.norm_rpow_eq_tsum h2 (x : ellTwo)
 90068    have hnN := lp.norm_rpow_eq_tsum h2 (numberOp x : ellTwo)
 90069    have hsum_le : ‖(x : ellTwo)‖ ^ (2 : ℝ≥0∞).toReal
 90070        ≤ ‖(numberOp x : ellTwo)‖ ^ (2 : ℝ≥0∞).toReal := by
 90071      rw [hnx, hnN]
 90072      exact Summable.tsum_le_tsum hcoord
 90073        ((lp.memℓp (x : ellTwo)).summable h2)
 90074        ((lp.memℓp (numberOp x : ellTwo)).summable h2)
 90075    have htoReal : (2 : ℝ≥0∞).toReal = 2 := by norm_num
 90076    rw [htoReal, Real.rpow_two, Real.rpow_two] at hsum_le
 90077    rw [one_mul]
 90078    have hnnx := norm_nonneg (x : ellTwo)
 90079    have hnnN := norm_nonneg (numberOp x)
 90080    nlinarith [hsum_le]
 90081  
 90082  /-- [KERNEL] ★★ O HABITANTE GENUÍNO: `GenuinelyUnboundedDiracData`
 90083      tem termo — o operador número auto-adjunto, ilimitado, com o Nome
 90084      no kernel e gap 1 = ω(I). A FACE DO CORNER FORTE TEM SEU OPERADOR. -/
 90085  def theGenuineDirac : GenuinelyUnboundedDiracData ellTwo where
 90086    D := numberOp
 90087    selfadjoint := numberOp_selfadjoint
 90088    gap := 1
 90089    gap_pos := one_pos
 90090    ker_witness :=
 90091      ⟨⟨firstInscription, single_mem_numberDomain 0⟩,
 90092        inscriptions_orthonormal.ne_zero 0,
 90093        numberOp_kills_first⟩
 90094    quad_gap := numberOp_quad_gap
 90095    unbounded := numberOp_unbounded
 90096  
 90097  end
 90098  
 90099  end TGLExt
 90100  ''',
 90101      "TGLExt/TailNet.lean":
 90102  r'''import TGLExt.NumberSelfAdjoint
 90103  
 90104  set_option autoImplicit false
 90105  set_option linter.unusedSectionVars false
 90106  set_option maxHeartbeats 1000000
 90107  
 90108  /-!
 90109  # A REDE DE CAUDAS: fibras ∞-DIMENSIONAIS — o último campo do Strong
 90110    [TGLExt — v106, o incremento 25 do programa SemifiniteAnalysis]
 90111  
 90112  O v101 habitou PhysicalNetData com fibras finito-dim (a honestidade
 90113  declarada); o tipo FORTE exige `core_infinite`. Esta pedra constrói a
 90114  rede que o satisfaz: as CAUDAS H_n = {x ∈ ℓ² | x_k = 0 ∀ k < n}, com
 90115  Region = ℕ e a ordem REVERSA (leR a b := b ≤ a):
 90116  
 90117  * cada cauda é FECHADA (interseção de kernels de funcionais-coordenada
 90118    contínuos) ⟹ COMPLETA; e ∞-DIMENSIONAL (contém e_k para k ≥ n);
 90119  * as inclusões são as canônicas (isométricas); a de 1→0 NÃO é
 90120    sobrejetiva (e₀ fora da imagem) — isotonia GENUÍNA;
 90121  * os locks são as restrições de T = 1−P₀ (T preserva as caudas);
 90122    fluxo genuíno exp(isT_n) por fibra; grupo externo Bool pelo flip;
 90123  * ★★ `theTailNet : PhysicalNetData ...` + ★★ `tailSub_not_finiteDimensional`
 90124    — o PRIMEIRO núcleo com fibra ∞-dim: `core_infinite` TEM testemunha.
 90125  
 90126  HONESTIDADE: a ação nas REGIÕES segue trivial (a geometria é o nível
 90127  da testemunha v2, não do Strong); III₁ segue no v2.
 90128  
 90129  β jamais literal. Sem sorry, sem axiom.
 90130  -/
 90131  
 90132  namespace TGLExt
 90133  
 90134  noncomputable section
 90135  
 90136  /-! ## A — as caudas -/
 90137  
 90138  /-- a cauda n: as sequências nulas abaixo de n. -/
 90139  def tailSub (n : ℕ) : Submodule ℂ ellTwo where
 90140    carrier := {x | ∀ k < n, x k = 0}
 90141    zero_mem' := by
 90142      intro k _
 90143      show (0 : ellTwo) k = 0
 90144      rw [lp.coeFn_zero]
 90145      rfl
 90146    add_mem' := by
 90147      intro a b ha hb k hk
 90148      show (a + b) k = 0
 90149      rw [lp.coeFn_add, Pi.add_apply, ha k hk, hb k hk, add_zero]
 90150    smul_mem' := by
 90151      intro c x hx k hk
 90152      show (c • x) k = 0
 90153      rw [lp.coeFn_smul, Pi.smul_apply, hx k hk, smul_zero]
 90154  
 90155  theorem mem_tailSub_iff {n : ℕ} {x : ellTwo} :
 90156      x ∈ tailSub n ↔ ∀ k < n, x k = 0 := Iff.rfl
 90157  
 90158  /-- a coordenada é o inner com a inscrição (a leitura contínua). -/
 90159  theorem coord_eq_inner (k : ℕ) (x : ellTwo) :
 90160      inner ℂ (inscriptions k) x = x k := by
 90161    rw [lp.inner_eq_tsum]
 90162    have hsupp : ∀ j ≠ k, inner ℂ ((inscriptions k) j) (x j) = 0 := by
 90163      intro j hj
 90164      rw [inscriptions_apply, if_neg hj]
 90165      simp
 90166    rw [tsum_eq_single k hsupp, inscriptions_apply, if_pos rfl,
 90167      RCLike.inner_apply, map_one, mul_one]
 90168  
 90169  theorem tailSub_isClosed (n : ℕ) : IsClosed (tailSub n : Set ellTwo) := by
 90170    have h : (tailSub n : Set ellTwo)
 90171        = ⋂ k ∈ Finset.range n, (innerSL ℂ (inscriptions k)) ⁻¹' {0} := by
 90172      ext x
 90173      simp only [Set.mem_iInter, Set.mem_preimage, Set.mem_singleton_iff,
 90174        Finset.mem_range, SetLike.mem_coe, mem_tailSub_iff]
 90175      constructor
 90176      · intro hx k hk
 90177        show inner ℂ (inscriptions k) x = 0
 90178        rw [coord_eq_inner]
 90179        exact hx k hk
 90180      · intro hx k hk
 90181        have := hx k hk
 90182        rwa [show (innerSL ℂ (inscriptions k)) x = inner ℂ (inscriptions k) x
 90183          from rfl, coord_eq_inner] at this
 90184    rw [h]
 90185    exact isClosed_biInter fun k _ =>
 90186      (isClosed_singleton).preimage (innerSL ℂ (inscriptions k)).continuous
 90187  
 90188  instance tailSub_complete (n : ℕ) : CompleteSpace (tailSub n) :=
 90189    (tailSub_isClosed n).completeSpace_coe
 90190  
 90191  /-- e_m mora na cauda n para m ≥ n. -/
 90192  theorem inscription_mem_tailSub {n m : ℕ} (h : n ≤ m) :
 90193      inscriptions m ∈ tailSub n := by
 90194    intro k hk
 90195    rw [inscriptions_apply, if_neg]
 90196    omega
 90197  
 90198  /-- [KERNEL] ★★ cada cauda é GENUINAMENTE ∞-dim (contém a família
 90199      ortonormal e_{n+m}). -/
 90200  theorem tailSub_not_finiteDimensional (n : ℕ) :
 90201      ¬ FiniteDimensional ℂ (tailSub n) := by
 90202    intro hfd
 90203    set d := Module.finrank ℂ (tailSub n) with hd
 90204    have hli0 : LinearIndependent ℂ
 90205        (fun m : ℕ => inscriptions (n + m)) :=
 90206      inscriptions_orthonormal.linearIndependent.comp _
 90207        (fun a b hab => by omega)
 90208    have hfam : ∀ m : ℕ, inscriptions (n + m) ∈ tailSub n :=
 90209      fun m => inscription_mem_tailSub (Nat.le_add_right n m)
 90210    have hli : LinearIndependent ℂ
 90211        (fun m : ℕ => (⟨inscriptions (n + m), hfam m⟩ : tailSub n)) := by
 90212      have hcomp : (fun m : ℕ => ((⟨inscriptions (n + m), hfam m⟩ :
 90213          tailSub n) : ellTwo)) = fun m => inscriptions (n + m) := rfl
 90214      exact (hli0.of_comp (tailSub n).subtype)
 90215    have hli2 : LinearIndependent ℂ
 90216        ((fun m : ℕ => (⟨inscriptions (n + m), hfam m⟩ : tailSub n))
 90217          ∘ (fun i : Fin (d + 1) => (i : ℕ))) :=
 90218      hli.comp _ Fin.val_injective
 90219    have hcard := hli2.fintype_card_le_finrank
 90220    rw [Fintype.card_fin] at hcard
 90221    omega
 90222  
 90223  /-! ## B — inclusões (ordem REVERSA: leR a b := b ≤ a) -/
 90224  
 90225  theorem tail_mono {a b : ℕ} (h : b ≤ a) : tailSub a ≤ tailSub b :=
 90226    fun _ hx k hk => hx k (lt_of_lt_of_le hk h)
 90227  
 90228  /-- a inclusão isométrica cauda a → cauda b (b ≤ a). -/
 90229  def tailIncl {a b : ℕ} (h : b ≤ a) : (tailSub a) →ₗᵢ[ℂ] (tailSub b) :=
 90230    ⟨Submodule.inclusion (tail_mono h), fun _ => rfl⟩
 90231  
 90232  /-- [KERNEL] ★★ a isotonia é GENUÍNA: 1→0 NÃO é sobrejetiva (e₀ fora). -/
 90233  theorem tailIncl_not_surjective :
 90234      ¬ Function.Surjective (tailIncl (Nat.zero_le 1)) := by
 90235    intro hsurj
 90236    have h0 : inscriptions 0 ∈ tailSub 0 := fun k hk => absurd hk (Nat.not_lt_zero k)
 90237    obtain ⟨y, hy⟩ := hsurj ⟨inscriptions 0, h0⟩
 90238    have hy' : (y : ellTwo) = inscriptions 0 := congrArg Subtype.val hy
 90239    have hy0 : (y : ellTwo) 0 = 0 := y.2 0 Nat.one_pos
 90240    rw [hy'] at hy0
 90241    rw [inscriptions_apply, if_pos rfl] at hy0
 90242    exact one_ne_zero hy0
 90243  
 90244  /-! ## C — os locks restritos e o flip -/
 90245  
 90246  theorem eraseFirst_mem_tail {n : ℕ} {x : ellTwo} (hx : x ∈ tailSub n) :
 90247      eraseFirst x ∈ tailSub n := by
 90248    intro k hk
 90249    have hn : 0 < n := lt_of_le_of_lt (Nat.zero_le k) hk
 90250    have hx0 : x 0 = 0 := hx 0 hn
 90251    have hP : firstAtom.starProjection x = 0 := by
 90252      unfold firstAtom
 90253      rw [Submodule.starProjection_singleton ℂ]
 90254      unfold firstInscription
 90255      rw [coord_eq_inner, hx0]
 90256      simp
 90257    rw [eraseFirst_apply, hP, sub_zero]
 90258    exact hx k hk
 90259  
 90260  /-- o lock da cauda: a restrição de T = 1 − P₀. -/
 90261  def tailLock (n : ℕ) : (tailSub n) →L[ℂ] (tailSub n) :=
 90262    { toFun := fun x => ⟨eraseFirst (x : ellTwo), eraseFirst_mem_tail x.2⟩
 90263      map_add' := fun x y => Subtype.ext (by
 90264        show eraseFirst ((x : ellTwo) + (y : ellTwo))
 90265          = eraseFirst (x : ellTwo) + eraseFirst (y : ellTwo)
 90266        exact map_add eraseFirst _ _)
 90267      map_smul' := fun c x => Subtype.ext (by
 90268        show eraseFirst (c • (x : ellTwo)) = c • eraseFirst (x : ellTwo)
 90269        exact map_smul eraseFirst c _)
 90270      cont := by
 90271        apply Continuous.subtype_mk
 90272        exact eraseFirst.continuous.comp continuous_subtype_val }
 90273  
 90274  theorem tailLock_symmetric (n : ℕ) :
 90275      ((tailLock n : (tailSub n) →L[ℂ] (tailSub n))
 90276        : (tailSub n) →ₗ[ℂ] (tailSub n)).IsSymmetric := by
 90277    intro x y
 90278    have hsym : ((eraseFirst : ellTwo →L[ℂ] ellTwo)
 90279        : ellTwo →ₗ[ℂ] ellTwo).IsSymmetric :=
 90280      (ContinuousLinearMap.isSelfAdjoint_iff_isSymmetric).mp eraseFirst_isSelfAdjoint
 90281    exact hsym (x : ellTwo) (y : ellTwo)
 90282  
 90283  theorem tailLock_selfadjoint (n : ℕ) : IsSelfAdjoint (tailLock n) :=
 90284    (tailLock_symmetric n).isSelfAdjoint
 90285  
 90286  theorem theFlip_mem_tail {n : ℕ} {x : ellTwo} (hx : x ∈ tailSub n) :
 90287      theFlip x ∈ tailSub n := by
 90288    have h1 : eraseFirst x ∈ tailSub n := eraseFirst_mem_tail hx
 90289    have h2 : theFlip x = eraseFirst x - firstAtom.starProjection x := rfl
 90290    intro k hk
 90291    have hn : 0 < n := lt_of_le_of_lt (Nat.zero_le k) hk
 90292    have hx0 : x 0 = 0 := hx 0 hn
 90293    have hP : firstAtom.starProjection x = 0 := by
 90294      unfold firstAtom
 90295      rw [Submodule.starProjection_singleton ℂ]
 90296      unfold firstInscription
 90297      rw [coord_eq_inner, hx0]
 90298      simp
 90299    rw [h2, hP, sub_zero]
 90300    exact h1 k hk
 90301  
 90302  /-- o flip restrito à cauda (equivalência isométrica: U² = 1). -/
 90303  def tailFlip (n : ℕ) : (tailSub n) ≃ₗᵢ[ℂ] (tailSub n) :=
 90304    { toFun := fun x => ⟨theFlip (x : ellTwo), theFlip_mem_tail x.2⟩
 90305      invFun := fun x => ⟨theFlip (x : ellTwo), theFlip_mem_tail x.2⟩
 90306      map_add' := fun x y => Subtype.ext (by
 90307        show theFlip ((x : ellTwo) + (y : ellTwo))
 90308          = theFlip (x : ellTwo) + theFlip (y : ellTwo)
 90309        exact map_add theFlip _ _)
 90310      map_smul' := fun c x => Subtype.ext (by
 90311        show theFlip (c • (x : ellTwo)) = c • theFlip (x : ellTwo)
 90312        exact map_smul theFlip c _)
 90313      left_inv := fun x => Subtype.ext (by
 90314        show theFlip (theFlip (x : ellTwo)) = (x : ellTwo)
 90315        calc theFlip (theFlip (x : ellTwo))
 90316            = (theFlip * theFlip) (x : ellTwo) := rfl
 90317          _ = (1 : ellTwo →L[ℂ] ellTwo) (x : ellTwo) := by rw [theFlip_sq]
 90318          _ = (x : ellTwo) := rfl)
 90319      right_inv := fun x => Subtype.ext (by
 90320        show theFlip (theFlip (x : ellTwo)) = (x : ellTwo)
 90321        calc theFlip (theFlip (x : ellTwo))
 90322            = (theFlip * theFlip) (x : ellTwo) := rfl
 90323          _ = (1 : ellTwo →L[ℂ] ellTwo) (x : ellTwo) := by rw [theFlip_sq]
 90324          _ = (x : ellTwo) := rfl)
 90325      norm_map' := fun x => by
 90326        show ‖theFlip (x : ellTwo)‖ = ‖(x : ellTwo)‖
 90327        have h := theFlip_inner (x : ellTwo) (x : ellTwo)
 90328        rw [inner_self_eq_norm_sq_to_K, inner_self_eq_norm_sq_to_K] at h
 90329        have hb : ‖theFlip (x : ellTwo)‖ ^ 2 = ‖(x : ellTwo)‖ ^ 2 := by
 90330          exact_mod_cast h
 90331        calc ‖theFlip (x : ellTwo)‖
 90332            = Real.sqrt (‖theFlip (x : ellTwo)‖ ^ 2) :=
 90333              (Real.sqrt_sq (norm_nonneg _)).symm
 90334          _ = Real.sqrt (‖(x : ellTwo)‖ ^ 2) := by rw [hb]
 90335          _ = ‖(x : ellTwo)‖ := Real.sqrt_sq (norm_nonneg _) }
 90336  
 90337  /-! ## D — a rede -/
 90338  
 90339  /-- [KERNEL] ★★ A REDE DE CAUDAS: PhysicalNetData com fibra ∞-DIM —
 90340      o último campo do certificado FORTE tem testemunha. -/
 90341  def theTailNet :
 90342      PhysicalNetData ℕ (fun a b => b ≤ a)
 90343        (fun n => tailSub n) (fun n => tailSub n) where
 90344    net :=
 90345      { locks := fun n => tailLock n
 90346        internal := fun n s => lockFlow (tailLock n) (tailLock_selfadjoint n) s
 90347        internalW := fun n s =>
 90348          (lockFlow (tailLock n) (tailLock_selfadjoint n) s).toLinearIsometry
 90349        internal_intertwines := fun n s x =>
 90350          lockFlow_commutes (tailLock n) (tailLock_selfadjoint n) s x
 90351        G := Bool
 90352        act := fun _ O => O
 90353        external := fun g n =>
 90354          if g then tailFlip n else LinearIsometryEquiv.refl ℂ _
 90355        externalW := fun g n =>
 90356          if g then (tailFlip n).toLinearIsometry
 90357          else (LinearIsometryEquiv.refl ℂ _).toLinearIsometry
 90358        external_intertwines := fun g n x => by
 90359          cases g
 90360          · rfl
 90361          · exact Subtype.ext (by
 90362              show eraseFirst (theFlip (x : ellTwo))
 90363                = theFlip (eraseFirst (x : ellTwo))
 90364              calc eraseFirst (theFlip (x : ellTwo))
 90365                  = (eraseFirst * theFlip) (x : ellTwo) := rfl
 90366                _ = (theFlip * eraseFirst) (x : ellTwo) := by
 90367                    rw [theFlip_comm_eraseFirst]
 90368                _ = theFlip (eraseFirst (x : ellTwo)) := rfl)
 90369        incl := fun h => tailIncl h
 90370        inclW := fun h => tailIncl h
 90371        incl_intertwines := fun h x => Subtype.ext rfl }
 90372    genuinely_isotone := ⟨1, 0, Nat.zero_le 1, tailIncl_not_surjective⟩
 90373    external_nontrivial := ⟨⟨true, false, by decide⟩⟩
 90374  
 90375  end
 90376  
 90377  end TGLExt
 90378  ''',
 90379      "TGLExt/StrongAssembly.lean":
 90380  r'''import TGLExt.TailNet
 90381  
 90382  set_option autoImplicit false
 90383  set_option linter.unusedSectionVars false
 90384  set_option maxHeartbeats 1000000
 90385  
 90386  /-!
 90387  # A MONTAGEM DO FORTE — e os TRÊS PRIMEIROS FLIPS honestos do gate
 90388    [TGLExt — v106, o incremento 26 do programa SemifiniteAnalysis]
 90389  
 90390  Com o Dirac genuíno (v105), a rede de caudas ∞-dim (v106a) e o frame
 90391  curvo (v104), o certificado FORTE se monta:
 90392  
 90393  * ★ `genuineDirac_kerSub` — ker(N) = o átomo do Nome (span{e₀}):
 90394    N z = 0 ⟹ z_n = 0 ∀n≥1 ⟹ z = z₀·e₀; o canto pesa τ = 1 = ω(I);
 90395  * ★★★ `theStrongCertificate : QGClosureCertificateStrong` — MONTADO
 90396    sob nome não-reservado (rede ∞-dim + Dirac ilimitado + canto 1 +
 90397    frame não-constante);
 90398  * ★★★ OS TRÊS FLIPS: `qgStrongCertificate_core` / `_corner` / `_frame`
 90399    — os nomes RESERVADOS pelo gate (v103) ganham termos com contratos
 90400    Σ' que FORÇAM o conteúdo forte. Na próxima rodada, o parser v99 lê
 90401    os axiomas e flipa as três flags SOZINHO — a PRIMEIRA movimentação
 90402    de flag da história do gate, POR CONSTRUÇÃO, jamais por declaração.
 90403    O VEREDITO NÃO SE MOVE: solder/einstein/witness seguem False; o selo
 90404    só escala com as SEIS formais + física + dado.
 90405  
 90406  HONESTIDADE: a rede de caudas tem ação trivial nas regiões e não é
 90407  III₁ — isso é conteúdo da TESTEMUNHA (v2, FullWitnessData), não do
 90408  Strong; o Strong exige exatamente o que estes termos provam.
 90409  
 90410  β jamais literal. Sem sorry, sem axiom.
 90411  -/
 90412  
 90413  namespace TGLExt
 90414  
 90415  open scoped ENNReal
 90416  
 90417  noncomputable section
 90418  
 90419  /-! ## A — o canto do Dirac genuíno: ker(N) = o átomo do Nome -/
 90420  
 90421  theorem genuineDirac_kerSub :
 90422      theGenuineDirac.toUnboundedDiracData.kerSub = firstAtom := by
 90423    apply le_antisymm
 90424    · rintro x ⟨z, hz, rfl⟩
 90425      -- z ∈ ker N.toFun: todas as coordenadas n≥1 morrem
 90426      have hz0 : ∀ n : ℕ, (n : ℂ) * (z : ellTwo) n = 0 := by
 90427        intro n
 90428        have hker : theGenuineDirac.D.toFun z = 0 := LinearMap.mem_ker.mp hz
 90429        have h : ((theGenuineDirac.D.toFun z : ellTwo)) n = ((0 : ellTwo)) n :=
 90430          congrArg (fun w : ellTwo => w n) hker
 90431        have hzero : ((0 : ellTwo)) n = 0 := by rw [lp.coeFn_zero]; rfl
 90432        rw [hzero] at h
 90433        exact h
 90434      have hcoord : ∀ n : ℕ, 1 ≤ n → (z : ellTwo) n = 0 := by
 90435        intro n hn
 90436        have h := hz0 n
 90437        have hne : (n : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
 90438        exact (mul_eq_zero.mp h).resolve_left hne
 90439      -- então z = z₀ • e₀
 90440      have hzeq : (z : ellTwo) = ((z : ellTwo) 0) • firstInscription := by
 90441        apply Subtype.ext
 90442        funext n
 90443        rw [lp.coeFn_smul, Pi.smul_apply]
 90444        unfold firstInscription
 90445        rw [inscriptions_apply]
 90446        rcases Nat.eq_zero_or_pos n with rfl | hn
 90447        · simp [smul_eq_mul]
 90448        · rw [if_neg (by omega : n ≠ 0), hcoord n hn]
 90449          simp
 90450      show (z : ellTwo) ∈ firstAtom
 90451      rw [hzeq]
 90452      exact Submodule.smul_mem _ _ (Submodule.mem_span_singleton_self _)
 90453    · intro x hx
 90454      obtain ⟨c, hc⟩ := Submodule.mem_span_singleton.mp hx
 90455      refine ⟨⟨x, ?_⟩, ?_, rfl⟩
 90456      · -- x = c • e₀ mora no domínio
 90457        rw [← hc]
 90458        exact Submodule.smul_mem numberDomain c (single_mem_numberDomain 0)
 90459      · -- e N x = 0
 90460        apply LinearMap.mem_ker.mpr
 90461        apply Subtype.ext
 90462        funext n
 90463        show (n : ℂ) * x n = (0 : ellTwo) n
 90464        rw [lp.coeFn_zero]
 90465        rw [← hc, lp.coeFn_smul, Pi.smul_apply]
 90466        unfold firstInscription
 90467        rw [inscriptions_apply]
 90468        rcases Nat.eq_zero_or_pos n with rfl | hn
 90469        · simp
 90470        · rw [if_neg (by omega : n ≠ 0)]
 90471          simp
 90472  
 90473  theorem genuineDirac_corner_pos :
 90474      0 < dimOrTop ℂ theGenuineDirac.toUnboundedDiracData.kerSub := by
 90475    rw [genuineDirac_kerSub, dimOrTop_firstAtom]
 90476    exact zero_lt_one
 90477  
 90478  theorem genuineDirac_corner_finite :
 90479      dimOrTop ℂ theGenuineDirac.toUnboundedDiracData.kerSub < ⊤ := by
 90480    rw [genuineDirac_kerSub, dimOrTop_firstAtom]
 90481    exact ENNReal.one_lt_top
 90482  
 90483  /-! ## B — A MONTAGEM (nome não-reservado primeiro: a ordem do rito) -/
 90484  
 90485  /-- [KERNEL] ★★★ O CERTIFICADO FORTE MONTADO: rede ∞-dim + Dirac
 90486      genuinamente ilimitado + canto τ=1=ω(I) + frame não-constante. -/
 90487  def theStrongCertificate : QGClosureCertificateStrong where
 90488    Region := ℕ
 90489    leR := fun a b => b ≤ a
 90490    H := fun n => tailSub n
 90491    W := fun n => tailSub n
 90492    core := theTailNet
 90493    core_infinite := ⟨0, tailSub_not_finiteDimensional 0⟩
 90494    ℍ := ellTwo
 90495    dirac := theGenuineDirac
 90496    home_infinite := ellTwo_not_finiteDimensional
 90497    corner_pos := genuineDirac_corner_pos
 90498    corner_finite := genuineDirac_corner_finite
 90499    frame := theCurvedFrame
 90500    frame_nonconstant := curvedFrame_nonconstant
 90501  
 90502  /-! ## C — OS TRÊS FLIPS (os nomes reservados ganham termos) -/
 90503  
 90504  /-- [KERNEL] ★★★ FLIP 1 — o núcleo AQFT forte: rede genuinamente
 90505      isótona, grupo não-trivial, fibra ∞-DIMENSIONAL. -/
 90506  def qgStrongCertificate_core :
 90507      Σ' (_ : PhysicalNetData ℕ (fun a b => b ≤ a)
 90508          (fun n => tailSub n) (fun n => tailSub n)),
 90509        ∃ O : ℕ, ¬ FiniteDimensional ℂ (tailSub O) :=
 90510    ⟨theTailNet, 0, tailSub_not_finiteDimensional 0⟩
 90511  
 90512  /-- [KERNEL] ★★★ FLIP 2 — o canto de Breuer forte: Dirac genuinamente
 90513      ILIMITADO auto-adjunto com canto 0 < τ < ∞ (τ = 1 = ω(I)). -/
 90514  def qgStrongCertificate_corner :
 90515      Σ' (d : GenuinelyUnboundedDiracData ellTwo),
 90516        0 < dimOrTop ℂ d.toUnboundedDiracData.kerSub
 90517          ∧ dimOrTop ℂ d.toUnboundedDiracData.kerSub < ⊤ :=
 90518    ⟨theGenuineDirac, genuineDirac_corner_pos, genuineDirac_corner_finite⟩
 90519  
 90520  /-- [KERNEL] ★★★ FLIP 3 — o four-frame forte: campo suave, det
 90521      invertível em toda parte, NÃO-constante. -/
 90522  def qgStrongCertificate_frame :
 90523      Σ' (f : SmoothFrameData), ∃ x y : Fin 4 → ℝ, f.E x ≠ f.E y :=
 90524    ⟨theCurvedFrame, curvedFrame_nonconstant⟩
 90525  
 90526  end
 90527  
 90528  end TGLExt
 90529  ''',
 90530      "TGLExt/SolderField.lean":
 90531  r'''import TGLExt.StrongAssembly
 90532  
 90533  set_option autoImplicit false
 90534  set_option linter.unusedSectionVars false
 90535  set_option maxHeartbeats 1000000
 90536  
 90537  /-!
 90538  # A SOLDA CONTÍNUA: o campo g(x) = E(x)ᵀ η E(x) — e o QUARTO FLIP
 90539    [TGLExt — v107, o incremento 27 do programa SemifiniteAnalysis]
 90540  
 90541  O v63 provou a solda PONTUAL (g = eᵀηe simétrica; det g = −det(e)²).
 90542  Esta pedra a eleva a CAMPO sobre o frame CURVO do v104:
 90543  
 90544  * `theSolderField` — g(x) = solderMetric4(E(x)) com E o frame curvo:
 90545    ★ diagonal explícita diag((1+x₀²)², −1, −1, −1);
 90546    ★ SIMÉTRICA em todo ponto; ★ SUAVE (C^∞ entrada a entrada);
 90547    ★ `theSolderField_det_neg` — det g(x) = −(1+x₀²)² < 0 em TODA PARTE:
 90548    o volume lorentziano JAMAIS degenera (a face do sinal, típada);
 90549    ★ NÃO-CONSTANTE (a solda é genuinamente curva — herda o forte);
 90550  * `SolderFieldData` — o contrato TIPADO do 4º flip: frame forte +
 90551    g nascida da solda + suavidade + det < 0 + não-constância;
 90552  * ★★★ `qgStrongCertificate_solder` — O QUARTO FLIP: o nome reservado
 90553    ganha termo com contrato Σ'. O selo NÃO se move (4 < 6).
 90554  
 90555  HONESTIDADE (a lição do v103 aplicada a nós mesmos): o contrato de
 90556  EINSTEIN **não** é tipado nesta pedra — um tipo sem CURVATURA como
 90557  estrutura seria mais fraco que o espírito da flag, e flipar sobre ele
 90558  seria bancada. A curvatura contínua (geometria riemanniana plena)
 90559  não está na mathlib de hoje: o 5º flip fica NOMEADO e reservado;
 90560  a assinatura plena (1,3) de Sylvester idem (det < 0 é a metade
 90561  honesta tipável em 4D).
 90562  
 90563  β jamais literal. Sem sorry, sem axiom.
 90564  -/
 90565  
 90566  namespace TGLExt
 90567  
 90568  open Matrix
 90569  
 90570  noncomputable section
 90571  
 90572  /-- O CAMPO SOLDADO: g(x) = E(x)ᵀ η E(x) sobre o frame curvo. -/
 90573  def theSolderField (x : Fin 4 → ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
 90574    solderMetric4 (theCurvedFrame.E x)
 90575  
 90576  /-- [KERNEL] ★ a forma diagonal explícita da solda curva. -/
 90577  theorem theSolderField_eq (x : Fin 4 → ℝ) :
 90578      theSolderField x
 90579        = Matrix.diagonal (fun i => if i = 0 then profileFn x ^ 2 else -1) := by
 90580    unfold theSolderField solderMetric4
 90581    rw [curvedFrame_E_apply, Matrix.diagonal_transpose]
 90582    unfold eta4
 90583    rw [Matrix.diagonal_mul_diagonal, Matrix.diagonal_mul_diagonal]
 90584    congr 1
 90585    funext i
 90586    fin_cases i <;> simp <;> ring
 90587  
 90588  /-- [KERNEL] ★ g é simétrica em todo ponto (herdado da solda pontual). -/
 90589  theorem theSolderField_symm (x : Fin 4 → ℝ) :
 90590      (theSolderField x)ᵀ = theSolderField x :=
 90591    solderMetric4_symm _
 90592  
 90593  /-- [KERNEL] ★ o determinante do campo: det g(x) = −(1+x₀²)². -/
 90594  theorem theSolderField_det (x : Fin 4 → ℝ) :
 90595      (theSolderField x).det = -(profileFn x ^ 2) := by
 90596    have hdet : (theCurvedFrame.E x).det = profileFn x := by
 90597      rw [curvedFrame_E_apply, Matrix.det_diagonal, Fin.prod_univ_four]
 90598      simp
 90599    unfold theSolderField
 90600    rw [solderMetric4_det, hdet]
 90601  
 90602  /-- [KERNEL] ★★ O VOLUME LORENTZIANO JAMAIS DEGENERA: det g(x) < 0 em
 90603      toda parte (a face do sinal em 4D, tipada; Sylvester pleno = nomeado). -/
 90604  theorem theSolderField_det_neg (x : Fin 4 → ℝ) :
 90605      (theSolderField x).det < 0 := by
 90606    rw [theSolderField_det]
 90607    have h := profileFn_pos x
 90608    nlinarith
 90609  
 90610  theorem theSolderField_nondegenerate (x : Fin 4 → ℝ) :
 90611      IsUnit (theSolderField x).det :=
 90612    isUnit_iff_ne_zero.mpr (ne_of_lt (theSolderField_det_neg x))
 90613  
 90614  /-- [KERNEL] ★ a solda é SUAVE (C^∞, entrada a entrada). -/
 90615  theorem theSolderField_smooth (i j : Fin 4) :
 90616      ContDiff ℝ (⊤ : ℕ∞) (fun x => theSolderField x i j) := by
 90617    have h : (fun x => theSolderField x i j)
 90618        = fun x => Matrix.diagonal
 90619            (fun k : Fin 4 => if k = 0 then profileFn x ^ 2 else -1) i j := by
 90620      funext x
 90621      rw [theSolderField_eq]
 90622    rw [h]
 90623    by_cases hij : i = j
 90624    · subst hij
 90625      by_cases hi : i = 0
 90626      · subst hi
 90627        have h2 : (fun x => Matrix.diagonal
 90628            (fun k : Fin 4 => if k = 0 then profileFn x ^ 2 else -1) 0 0)
 90629            = fun x => profileFn x ^ 2 := by
 90630          funext x
 90631          simp [Matrix.diagonal_apply]
 90632        rw [h2]
 90633        exact profileFn_smooth.pow 2
 90634      · have h2 : (fun x => Matrix.diagonal
 90635            (fun k : Fin 4 => if k = 0 then profileFn x ^ 2 else -1) i i)
 90636            = fun _ => (-1 : ℝ) := by
 90637          funext x
 90638          simp [Matrix.diagonal_apply, hi]
 90639        rw [h2]
 90640        exact contDiff_const
 90641    · have h2 : (fun x => Matrix.diagonal
 90642          (fun k : Fin 4 => if k = 0 then profileFn x ^ 2 else -1) i j)
 90643          = fun _ => (0 : ℝ) := by
 90644        funext x
 90645        simp [Matrix.diagonal_apply, hij]
 90646      rw [h2]
 90647      exact contDiff_const
 90648  
 90649  /-- [KERNEL] ★ a solda é genuinamente CURVA: g NÃO é constante. -/
 90650  theorem theSolderField_nonconstant :
 90651      ∃ x y : Fin 4 → ℝ, theSolderField x ≠ theSolderField y := by
 90652    refine ⟨(fun _ => 1), (fun _ => 0), fun h => ?_⟩
 90653    have h00 := congrArg (fun M : Matrix (Fin 4) (Fin 4) ℝ => M 0 0) h
 90654    rw [theSolderField_eq, theSolderField_eq] at h00
 90655    simp only [Matrix.diagonal_apply, if_pos rfl] at h00
 90656    unfold profileFn at h00
 90657    norm_num at h00
 90658  
 90659  /-! ## O contrato tipado do 4º flip -/
 90660  
 90661  /-- [DATA — o contrato FORTE da solda] frame forte + métrica NASCIDA da
 90662      solda (g = EᵀηE) + suavidade + volume lorentziano nunca-nulo +
 90663      não-constância (a solda plana da bancada NÃO entra). -/
 90664  structure SolderFieldData where
 90665    frame : SmoothFrameData
 90666    g : (Fin 4 → ℝ) → Matrix (Fin 4) (Fin 4) ℝ
 90667    solder_eq : ∀ x, g x = solderMetric4 (frame.E x)
 90668    g_symm : ∀ x, (g x)ᵀ = g x
 90669    g_smooth : ∀ i j : Fin 4, ContDiff ℝ (⊤ : ℕ∞) (fun x => g x i j)
 90670    lorentz_det : ∀ x, (g x).det < 0
 90671    frame_nonconstant : ∃ x y : Fin 4 → ℝ, frame.E x ≠ frame.E y
 90672  
 90673  /-- [KERNEL] ★★ o habitante: a solda curva completa. -/
 90674  def theSolderData : SolderFieldData where
 90675    frame := theCurvedFrame
 90676    g := theSolderField
 90677    solder_eq := fun _ => rfl
 90678    g_symm := theSolderField_symm
 90679    g_smooth := theSolderField_smooth
 90680    lorentz_det := theSolderField_det_neg
 90681    frame_nonconstant := curvedFrame_nonconstant
 90682  
 90683  /-- [KERNEL] ★★★ O QUARTO FLIP: o nome reservado do gate ganha termo —
 90684      solda forte com métrica não-constante. O selo NÃO se move (4 < 6). -/
 90685  def qgStrongCertificate_solder :
 90686      Σ' (s : SolderFieldData), ∃ x y : Fin 4 → ℝ, s.g x ≠ s.g y :=
 90687    ⟨theSolderData, theSolderField_nonconstant⟩
 90688  
 90689  /-- [KERNEL — cola] a solda e o certificado forte compartilham o MESMO
 90690      frame (o par é compatível; o mestre contínuo é o 5º flip, nomeado). -/
 90691  theorem solder_frame_eq_strong :
 90692      theSolderData.frame = theStrongCertificate.frame := rfl
 90693  
 90694  end
 90695  
 90696  end TGLExt
 90697  ''',
 90698      "TGLExt/FirstCurvature.lean":
 90699  r'''import TGLExt.SolderField
 90700  
 90701  set_option autoImplicit false
 90702  set_option linter.unusedSectionVars false
 90703  set_option maxHeartbeats 1000000
 90704  
 90705  /-!
 90706  # A PRIMEIRA CURVATURA: a parede começa a cair — à mão
 90707    [TGLExt — v108, o incremento 28 do programa SemifiniteAnalysis]
 90708  
 90709  A mathlib de hoje NÃO tem teoria de conexão/curvatura (varrido: só
 90710  métrica riemanniana em fibrados). Esta pedra constrói a primeira peça
 90711  À MÃO, no ansatz diagonal estático g = diag(q(x₁)²,−1,−1,−1) com
 90712  q(s) = 1+s², onde a redução clássica de Levi-Civita a UMA variável
 90713  [KNOWN] deixa três símbolos: Γ⁰₀₁ = q′/q, Γ¹₀₀ = q·q′, e a componente
 90714  R¹₀₀₁ = −∂₁Γ¹₀₀ + Γ¹₀₀·Γ⁰₀₁:
 90715  
 90716  * ★ `Gamma001_from_metric` / `Gamma100_from_metric` — os símbolos
 90717    DERIVADOS da métrica (a fórmula ½g⁻¹∂g do ansatz, provada);
 90718  * ★★★ `Riemann1001_eq` — R¹₀₀₁(s) = −2·q(s): A PRIMEIRA CURVATURA
 90719    CALCULADA E PROVADA EM KERNEL;
 90720  * ★★ `Riemann1001_neg` — R¹₀₀₁ < 0 EM TODA PARTE: a solda estática é
 90721    GENUINAMENTE CURVA (não há gauge que a aplane);
 90722  * ★★ O PAR DA RÉGUA — `time_ansatz_r1001_zero`: no ansatz TEMPORAL do
 90723    v107 (p(x₀)), a MESMA fórmula dá R¹₀₀₁ ≡ 0 (Γ¹₀₀ = 0 pois
 90724    ∂₁g₀₀ = 0): NÃO-CONSTÂNCIA ≠ CURVATURA — a honestidade sobre o
 90725    próprio v107, como teorema (o perfil temporal é gauge; o espacial
 90726    é físico);
 90727  * `theStaticFrame`/`theStaticSolderData` — a solda genuinamente curva
 90728    habita o MESMO contrato `SolderFieldData` (a base do arco de
 90729    Einstein).
 90730  
 90731  NENHUMA flag se move: einstein exige o MESTRE contínuo (Ricci, tensor
 90732  de Einstein, Clausius local — o arco continua); esta pedra é o
 90733  primeiro tijolo da camada que faltava. β jamais literal. Sem sorry,
 90734  sem axiom.
 90735  -/
 90736  
 90737  namespace TGLExt
 90738  
 90739  open Matrix
 90740  
 90741  noncomputable section
 90742  
 90743  /-! ## A — o cálculo de 1 variável (a redução do ansatz) -/
 90744  
 90745  /-- o perfil espacial: q(s) = 1 + s². -/
 90746  def qfun (s : ℝ) : ℝ := 1 + s ^ 2
 90747  
 90748  theorem qfun_pos (s : ℝ) : 0 < qfun s := by unfold qfun; positivity
 90749  
 90750  theorem qfun_ne_zero (s : ℝ) : qfun s ≠ 0 := ne_of_gt (qfun_pos s)
 90751  
 90752  theorem qfun_deriv (s : ℝ) : deriv qfun s = 2 * s := by
 90753    unfold qfun
 90754    simp
 90755  
 90756  /-- Γ⁰₀₁ = q′/q (o símbolo temporal-espacial do ansatz). -/
 90757  def Gamma001 (s : ℝ) : ℝ := deriv qfun s / qfun s
 90758  
 90759  /-- Γ¹₀₀ = q·q′ (o símbolo espacial-temporal do ansatz). -/
 90760  def Gamma100 (s : ℝ) : ℝ := qfun s * deriv qfun s
 90761  
 90762  theorem Gamma001_eq (s : ℝ) : Gamma001 s = 2 * s / (1 + s ^ 2) := by
 90763    unfold Gamma001 qfun
 90764    rw [show deriv (fun s : ℝ => 1 + s ^ 2) s = 2 * s from by simp]
 90765  
 90766  theorem Gamma100_eq (s : ℝ) : Gamma100 s = 2 * s + 2 * s ^ 3 := by
 90767    unfold Gamma100 qfun
 90768    rw [show deriv (fun s : ℝ => 1 + s ^ 2) s = 2 * s from by simp]
 90769    ring
 90770  
 90771  theorem qfun_hasDeriv (s : ℝ) : HasDerivAt qfun (2 * s) s := by
 90772    unfold qfun
 90773    simpa using ((hasDerivAt_pow 2 s).const_add (1 : ℝ))
 90774  
 90775  theorem qsq_deriv (s : ℝ) :
 90776      deriv (fun t => qfun t ^ 2) s = 2 * qfun s * (2 * s) := by
 90777    have h : HasDerivAt (fun t => qfun t * qfun t)
 90778        (2 * s * qfun s + qfun s * (2 * s)) s :=
 90779      (qfun_hasDeriv s).mul (qfun_hasDeriv s)
 90780    have heq : (fun t => qfun t ^ 2) = fun t => qfun t * qfun t := by
 90781      funext t
 90782      ring
 90783    rw [heq, h.deriv]
 90784    ring
 90785  
 90786  /-- [KERNEL] ★ Γ⁰₀₁ DERIVADO da métrica: q′/q = (1/(2q²))·(q²)′ —
 90787      a fórmula de Levi-Civita ½g⁰⁰∂₁g₀₀ do ansatz, provada. -/
 90788  theorem Gamma001_from_metric (s : ℝ) :
 90789      Gamma001 s = (1 / (2 * qfun s ^ 2)) * deriv (fun t => qfun t ^ 2) s := by
 90790    rw [qsq_deriv, Gamma001_eq]
 90791    have h := qfun_ne_zero s
 90792    unfold qfun at h ⊢
 90793    field_simp
 90794  
 90795  /-- [KERNEL] ★ Γ¹₀₀ DERIVADO da métrica: q·q′ = ½·(q²)′ —
 90796      a fórmula −½g¹¹∂₁g₀₀ do ansatz (g¹¹ = −1), provada. -/
 90797  theorem Gamma100_from_metric (s : ℝ) :
 90798      Gamma100 s = (1 / 2) * deriv (fun t => qfun t ^ 2) s := by
 90799    rw [qsq_deriv]
 90800    unfold Gamma100
 90801    rw [qfun_deriv]
 90802    ring
 90803  
 90804  /-! ## B — A CURVATURA: R¹₀₀₁ = −∂₁Γ¹₀₀ + Γ¹₀₀·Γ⁰₀₁ -/
 90805  
 90806  /-- a componente R¹₀₀₁ do ansatz (os demais termos da fórmula geral
 90807      são nulos no ansatz — a redução [KNOWN] do cabeçalho). -/
 90808  def Riemann1001 (s : ℝ) : ℝ := - deriv Gamma100 s + Gamma100 s * Gamma001 s
 90809  
 90810  /-- [KERNEL] ★★★ A PRIMEIRA CURVATURA: R¹₀₀₁(s) = −2·q(s) —
 90811      calculada e provada. -/
 90812  theorem Riemann1001_eq (s : ℝ) : Riemann1001 s = -(2 * qfun s) := by
 90813    unfold Riemann1001
 90814    have hG : Gamma100 = fun t => 2 * t + 2 * t ^ 3 := funext Gamma100_eq
 90815    have hpoly : HasDerivAt (fun t : ℝ => 2 * t + 2 * t ^ 3)
 90816        (2 * 1 + 2 * (3 * s ^ 2)) s := by
 90817      have h1 : HasDerivAt (fun t : ℝ => t) 1 s := hasDerivAt_id s
 90818      have h3 : HasDerivAt (fun t : ℝ => t ^ 3) (3 * s ^ 2) s := by
 90819        simpa using hasDerivAt_pow 3 s
 90820      exact (h1.const_mul 2).add (h3.const_mul 2)
 90821    have hd : deriv Gamma100 s = 2 + 6 * s ^ 2 := by
 90822      rw [hG, hpoly.deriv]
 90823      ring
 90824    rw [hd, Gamma100_eq, Gamma001_eq]
 90825    have h : (1 : ℝ) + s ^ 2 ≠ 0 := by positivity
 90826    unfold qfun
 90827    field_simp
 90828    ring
 90829  
 90830  /-- [KERNEL] ★★ CURVA EM TODA PARTE: R¹₀₀₁ < 0 — nenhum gauge aplana
 90831      a solda estática. -/
 90832  theorem Riemann1001_neg (s : ℝ) : Riemann1001 s < 0 := by
 90833    rw [Riemann1001_eq]
 90834    have h := qfun_pos s
 90835    linarith
 90836  
 90837  /-! ## C — O PAR DA RÉGUA: o ansatz temporal do v107 é PLANO -/
 90838  
 90839  /-- no ansatz TEMPORAL (p(x₀); ∂₁g₀₀ = 0), o símbolo Γ¹₀₀ é NULO —
 90840      a mesma fórmula −½g¹¹∂₁g₀₀ com derivada espacial zero. -/
 90841  def timeGamma100 : ℝ → ℝ := fun _ => 0
 90842  
 90843  /-- [KERNEL] ★★ NÃO-CONSTÂNCIA ≠ CURVATURA: no ansatz temporal a
 90844      MESMA fórmula dá R¹₀₀₁ ≡ 0 — a honestidade sobre o próprio v107
 90845      como TEOREMA (o perfil temporal é gauge; o espacial é físico). -/
 90846  theorem time_ansatz_r1001_zero (s : ℝ) :
 90847      - deriv timeGamma100 s + timeGamma100 s * Gamma001 s = 0 := by
 90848    unfold timeGamma100
 90849    simp
 90850  
 90851  /-! ## D — a solda genuinamente curva habita o contrato -/
 90852  
 90853  /-- o frame estático: E(x) = diag(q(x₁), 1, 1, 1). -/
 90854  def theStaticFrame : SmoothFrameData where
 90855    E := fun x => Matrix.diagonal (fun i => if i = 0 then qfun (x 1) else 1)
 90856    smooth := by
 90857      intro i j
 90858      have hq : ContDiff ℝ (⊤ : ℕ∞) (fun x : Fin 4 → ℝ => qfun (x 1)) := by
 90859        unfold qfun
 90860        exact contDiff_const.add ((contDiff_apply ℝ ℝ (1 : Fin 4)).pow 2)
 90861      by_cases hij : i = j
 90862      · subst hij
 90863        by_cases hi : i = 0
 90864        · subst hi
 90865          have h : (fun x : Fin 4 → ℝ => Matrix.diagonal
 90866              (fun k : Fin 4 => if k = 0 then qfun (x 1) else 1) 0 0)
 90867              = fun x => qfun (x 1) := by
 90868            funext x
 90869            simp [Matrix.diagonal_apply]
 90870          rw [h]
 90871          exact hq
 90872        · have h : (fun x : Fin 4 → ℝ => Matrix.diagonal
 90873              (fun k : Fin 4 => if k = 0 then qfun (x 1) else 1) i i)
 90874              = fun _ => (1 : ℝ) := by
 90875            funext x
 90876            simp [Matrix.diagonal_apply, hi]
 90877          rw [h]
 90878          exact contDiff_const
 90879      · have h : (fun x : Fin 4 → ℝ => Matrix.diagonal
 90880            (fun k : Fin 4 => if k = 0 then qfun (x 1) else 1) i j)
 90881            = fun _ => (0 : ℝ) := by
 90882          funext x
 90883          simp [Matrix.diagonal_apply, hij]
 90884        rw [h]
 90885        exact contDiff_const
 90886    det_unit := fun x => by
 90887      have h : (Matrix.diagonal
 90888          (fun i : Fin 4 => if i = 0 then qfun (x 1) else 1)).det
 90889          = qfun (x 1) := by
 90890        rw [Matrix.det_diagonal, Fin.prod_univ_four]
 90891        simp
 90892      rw [h]
 90893      exact isUnit_iff_ne_zero.mpr (qfun_ne_zero (x 1))
 90894  
 90895  theorem theStaticFrame_E_apply (x : Fin 4 → ℝ) :
 90896      theStaticFrame.E x
 90897        = Matrix.diagonal (fun i => if i = 0 then qfun (x 1) else 1) := rfl
 90898  
 90899  /-- o campo soldado estático: g(x) = E(x)ᵀ η E(x). -/
 90900  def theStaticSolder (x : Fin 4 → ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
 90901    solderMetric4 (theStaticFrame.E x)
 90902  
 90903  theorem theStaticSolder_det (x : Fin 4 → ℝ) :
 90904      (theStaticSolder x).det = -(qfun (x 1) ^ 2) := by
 90905    have hdet : (theStaticFrame.E x).det = qfun (x 1) := by
 90906      rw [theStaticFrame_E_apply, Matrix.det_diagonal, Fin.prod_univ_four]
 90907      simp
 90908    unfold theStaticSolder
 90909    rw [solderMetric4_det, hdet]
 90910  
 90911  theorem theStaticSolder_det_neg (x : Fin 4 → ℝ) :
 90912      (theStaticSolder x).det < 0 := by
 90913    rw [theStaticSolder_det]
 90914    have h := qfun_pos (x 1)
 90915    nlinarith
 90916  
 90917  theorem theStaticFrame_nonconstant :
 90918      ∃ x y : Fin 4 → ℝ, theStaticFrame.E x ≠ theStaticFrame.E y := by
 90919    refine ⟨(fun _ => 1), (fun _ => 0), fun h => ?_⟩
 90920    have h00 := congrArg (fun M : Matrix (Fin 4) (Fin 4) ℝ => M 0 0) h
 90921    rw [theStaticFrame_E_apply, theStaticFrame_E_apply] at h00
 90922    simp only [Matrix.diagonal_apply, if_pos rfl] at h00
 90923    unfold qfun at h00
 90924    norm_num at h00
 90925  
 90926  /-- [KERNEL] ★★ a solda GENUINAMENTE CURVA habita o mesmo contrato
 90927      `SolderFieldData` — a base do arco de Einstein. -/
 90928  def theStaticSolderData : SolderFieldData where
````
