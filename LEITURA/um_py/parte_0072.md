<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 72 de 542 · reading edition, part 72 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 94.240 a 95.880 do um.py; bytes [5764881, 5833385) da fonte (o original exato desta faixa: `curl -L -r 5764881-5833384 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0071.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0073.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0072.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 94240                _ = theFlip (eraseFirst ((WithLp.fst x : tailSub O.2) : ellTwo)) := rfl)
 94241        incl := fun h =>
 94242          prodL2MapLI (tailIncl h.2)
 94243            (LinearIsometryEquiv.refl ℂ SpacetimeL2).toLinearIsometry
 94244        inclW := fun h => tailIncl h.2
 94245        incl_intertwines := fun _ x => Subtype.ext rfl }
 94246    genuinely_isotone := by
 94247      refine ⟨((fun _ => 0 : Fin 4 → ℝ), 1), ((fun _ => 0 : Fin 4 → ℝ), 0),
 94248        ⟨rfl, Nat.zero_le 1⟩, fun hsurj => ?_⟩
 94249      apply tailIncl_not_surjective
 94250      intro y
 94251      obtain ⟨ξ, hξ⟩ := hsurj (WithLp.toLp 2 (y, 0))
 94252      exact ⟨WithLp.fst ξ,
 94253        congrArg (fun z : fusedFiber ((fun _ => 0 : Fin 4 → ℝ), 0) =>
 94254          WithLp.fst z) hξ⟩
 94255    external_nontrivial := by
 94256      show Nontrivial PoincareGroup
 94257      refine ⟨⟨⟨(fun _ => 1 : Fin 4 → ℝ), 1⟩, 1, fun h => ?_⟩⟩
 94258      have htr := congrArg PoincareGroup.tr h
 94259      have h0 := congrArg (fun v : Fin 4 → ℝ => v 0) htr
 94260      simp only [poincare_one_tr] at h0
 94261      norm_num at h0
 94262  
 94263  /-! ## E — o certificado forte fundido e A TESTEMUNHA -/
 94264  
 94265  @[reducible] def theFusedStrong : QGClosureCertificateStrong where
 94266    Region := PoinRegion
 94267    leR := poinLe
 94268    H := fusedFiber
 94269    W := fun O => tailSub O.2
 94270    core := theFusedNet
 94271    core_infinite := ⟨((fun _ => 0 : Fin 4 → ℝ), 0),
 94272      fusedFiber_not_finiteDimensional _⟩
 94273    ℍ := ellTwo
 94274    dirac := theGenuineDirac
 94275    home_infinite := ellTwo_not_finiteDimensional
 94276    corner_pos := genuineDirac_corner_pos
 94277    corner_finite := genuineDirac_corner_finite
 94278    frame := theCurvedFrame
 94279    frame_nonconstant := curvedFrame_nonconstant
 94280  
 94281  /-- [KERNEL] ★★★ A TESTEMUNHA FUNDIDA: Poincaré fiel nas regiões E
 94282      dentro das fibras — sob nome NÃO-reservado (o V2 segue reservado:
 94283      resta III₁). -/
 94284  def theFusedWitness : FullWitnessData where
 94285    toQGClosureCertificateStrong := theFusedStrong
 94286    act_one := fun O => poinAct_one O
 94287    act_mul := fun g h O => poinAct_mul g h O
 94288    act_mono := fun g {O₁ O₂} h => poinAct_mono g h
 94289    geometric_nontrivial := by
 94290      dsimp only [theFusedStrong, theFusedNet]
 94291      refine ⟨⟨(fun _ => 1 : Fin 4 → ℝ), 1⟩,
 94292        ((fun _ => 0 : Fin 4 → ℝ), 0), fun h => ?_⟩
 94293      have hfst := congrArg Prod.fst h
 94294      have h0 := congrArg (fun v : Fin 4 → ℝ => v 0) hfst
 94295      unfold poinAct pAct at h0
 94296      simp only [lorentzGrp_one_val, Matrix.one_mulVec] at h0
 94297      norm_num at h0
 94298    flow_law := fun O s t x => by
 94299      dsimp only [theFusedStrong, theFusedNet]
 94300      apply fused_ext
 94301      · exact lockFlow_add (tailLock O.2) (tailLock_selfadjoint O.2) s t
 94302          (WithLp.fst x)
 94303      · rfl
 94304    covariant_inclusions := fun g {O₁ O₂} hle x => by
 94305      dsimp only [theFusedStrong, theFusedNet]
 94306      apply fused_ext
 94307      · by_cases hdet : g.lor.1.det = 1
 94308        · simp only [hdet, if_pos]
 94309          exact Subtype.ext rfl
 94310        · simp only [hdet, if_neg, not_false_iff]
 94311          exact Subtype.ext rfl
 94312      · rfl
 94313  
 94314  /-! ## F — os teoremas da fusão -/
 94315  
 94316  /-- [KERNEL] ★★★ NENHUMA DIREÇÃO É CEGA NAS FIBRAS: todo g ≠ 1 move
 94317      algum vetor DENTRO da fibra fundida (pela componente L² fiel). -/
 94318  theorem fused_fiber_faithful (g : PoincareGroup) (hg : g ≠ 1) :
 94319      ∃ ξ : fusedFiber ((fun _ => 0 : Fin 4 → ℝ), (0 : ℕ)),
 94320        theFusedNet.net.external g ((fun _ => 0 : Fin 4 → ℝ), (0 : ℕ)) ξ ≠ ξ := by
 94321    obtain ⟨F, hF⟩ := regularRep_faithful g hg
 94322    refine ⟨WithLp.toLp 2 (0, F), fun h => hF ?_⟩
 94323    exact congrArg (fun ξ : fusedFiber ((fun _ => 0 : Fin 4 → ℝ), (0 : ℕ)) =>
 94324      WithLp.snd ξ) h
 94325  
 94326  /-- [KERNEL] ★★ A HONESTIDADE DO v116 SUPERADA: o boost (setor próprio,
 94327      antes CEGO nas fibras) agora MOVE vetores dentro da fibra fundida. -/
 94328  theorem fused_boost_moves_fiber (χ : ℝ) (hχ : χ ≠ 0) :
 94329      ∃ ξ : fusedFiber ((fun _ => 0 : Fin 4 → ℝ), (0 : ℕ)),
 94330        theFusedNet.net.external (boostElement χ)
 94331          ((fun _ => 0 : Fin 4 → ℝ), (0 : ℕ)) ξ ≠ ξ :=
 94332    fused_fiber_faithful (boostElement χ) (boostElement_ne_one χ hχ)
 94333  
 94334  end
 94335  
 94336  end TGLExt
 94337  ''',
 94338      "TGLExt/PowersLadder.lean":
 94339  r'''import TGLExt.FusedWitness
 94340  import Mathlib.LinearAlgebra.Matrix.Kronecker
 94341  import Mathlib.Data.Matrix.Basis
 94342  
 94343  set_option autoImplicit false
 94344  set_option linter.unusedSectionVars false
 94345  set_option linter.unusedVariables false
 94346  set_option maxHeartbeats 1000000
 94347  
 94348  /-!
 94349  # A ESCADA DE POWERS: a semente de Araki–Woods — o terceiro assassino de traço
 94350    [TGLExt — v124, o incremento 43 do programa SemifiniteAnalysis]
 94351  
 94352  III₁ é a última parede formal da testemunha. Sua forma exata está nomeada
 94353  desde o v119: Araki–Woods — produtos tensoriais infinitos com estados-
 94354  produto. Esta pedra constrói a FACE FINITA COMPLETA dessa construção:
 94355  
 94356  * ★★ `block_modular_identity` — TOMITA NO BLOCO: φ_ρ(ab) = φ_ρ(b·ρaρ⁻¹)
 94357    para TODA densidade invertível, por ciclicidade do traço — a identidade
 94358    modular (KMS em tempo imaginário) na face de matriz;
 94359  * `powersState` — o estado de Powers φ_λ no bloco 2×2 (normalizado,
 94360    positivo);
 94361  * ★★ `powers_ratio_witness` — A TESTEMUNHA DE RAZÃO: φ_λ(E₀₁E₁₀) =
 94362    λ·φ_λ(E₁₀E₀₁) — a assimetria λ que mata a tracialidade
 94363    (`powersState_not_tracial`: λ ≠ 1 ⟹ φ_λ NÃO é traço);
 94364  * ★ `blockFlow_eigen` — o FLUXO do bloco σ(a) = ρaρ⁻¹ tem E₀₁ como
 94365    autovetor de autovalor λ — o espectro modular do bloco;
 94366  * ★★★ `ratioWitness_kron` + `powers_ladder` — A LEI DA ESCADA: testemunhas
 94367    de razão COMPÕEM por produto de Kronecker (r₁·r₂); a cadeia de N blocos
 94368    carrega a razão λ^N — a assimetria AMPLIFICA exponencialmente;
 94369  * ★★★ `zero_mem_closure_ratio_spectrum` — A MARCA DE III: 0 pertence ao
 94370    FECHO do espectro de razões {λ^N} — a semente da S-invariante de Connes
 94371    tocando o zero; e `no_trace_floor` — NENHUM piso tracial sobrevive à
 94372    escada: para todo c > 0 existe N com λ^N < c. O terceiro assassino de
 94373    traço (v45: o fluxo; v119: a álgebra; v124: o FLUXO-PRODUTO na escada).
 94374  
 94375  O QUE RESTA (nomeado, sem véu): o FATOR infinito (ITPFI R_λ; III_λ; III₁
 94376  por mistura) — o limite indutivo da escada com o estado-produto. A escada
 94377  está construída e a lei de composição provada; o limite é o programa.
 94378  
 94379  β jamais literal. Sem sorry, sem axiom.
 94380  -/
 94381  
 94382  namespace TGLExt
 94383  
 94384  open Kronecker Matrix
 94385  open scoped ComplexConjugate
 94386  
 94387  noncomputable section
 94388  
 94389  /-! ## A — Tomita no bloco: a identidade modular por ciclicidade -/
 94390  
 94391  /-- [KERNEL] ★★ A IDENTIDADE MODULAR NO BLOCO: φ_ρ(ab) = φ_ρ(b·σ(a)) com
 94392      σ(a) = ρaρ⁻¹ — Tomita na face de matriz, por ciclicidade do traço. -/
 94393  theorem block_modular_identity {n : Type} [Fintype n] [DecidableEq n]
 94394      (ρ a b : Matrix n n ℂ) [Invertible ρ] :
 94395      trace (ρ * (a * b)) = trace (ρ * (b * (ρ * a * ⅟ρ))) := by
 94396    have h1 : trace (ρ * (a * b)) = trace (b * (ρ * a)) := by
 94397      rw [← mul_assoc]
 94398      exact trace_mul_comm (ρ * a) b
 94399    have h2 : trace (ρ * (b * (ρ * a * ⅟ρ))) = trace (b * (ρ * a)) := by
 94400      have e1 : ρ * (b * (ρ * a * ⅟ρ)) = (ρ * (b * (ρ * a))) * ⅟ρ := by
 94401        simp only [mul_assoc]
 94402      rw [e1, trace_mul_comm, ← mul_assoc, invOf_mul_self, one_mul]
 94403    rw [h1, ← h2]
 94404  
 94405  /-! ## B — o estado de Powers no bloco 2×2 -/
 94406  
 94407  /-- a densidade de Powers: pesos λ/(1+λ) e 1/(1+λ). -/
 94408  def powersDensity (l : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
 94409    diagonal fun i =>
 94410      if i = 0 then ((l / (1 + l) : ℝ) : ℂ) else ((1 / (1 + l) : ℝ) : ℂ)
 94411  
 94412  /-- o estado de Powers: φ_λ(a) = Tr(ρ_λ a). -/
 94413  def powersState (l : ℝ) (a : Matrix (Fin 2) (Fin 2) ℂ) : ℂ :=
 94414    trace (powersDensity l * a)
 94415  
 94416  theorem powersState_apply (l : ℝ) (a : Matrix (Fin 2) (Fin 2) ℂ) :
 94417      powersState l a
 94418        = ((l / (1 + l) : ℝ) : ℂ) * a 0 0 + ((1 / (1 + l) : ℝ) : ℂ) * a 1 1 := by
 94419    unfold powersState powersDensity
 94420    rw [trace, Fin.sum_univ_two, diag_apply, diag_apply, diagonal_mul,
 94421      diagonal_mul, if_pos (rfl : (0 : Fin 2) = 0),
 94422      if_neg (show ¬(1 : Fin 2) = 0 by decide)]
 94423  
 94424  /-- [KERNEL] ★ o estado é normalizado: φ_λ(1) = 1. -/
 94425  theorem powersState_one (l : ℝ) (hl : 0 < l) : powersState l 1 = 1 := by
 94426    rw [powersState_apply]
 94427    have hne : (1 : ℝ) + l ≠ 0 := by positivity
 94428    rw [one_apply_eq, one_apply_eq, mul_one, mul_one, ← Complex.ofReal_add,
 94429      show l / (1 + l) + 1 / (1 + l) = 1 by
 94430        field_simp
 94431        ring]
 94432    norm_num
 94433  
 94434  /-- [KERNEL] ★ o estado é POSITIVO: φ_λ(a†a) tem parte real ≥ 0. -/
 94435  theorem powersState_positive (l : ℝ) (hl : 0 < l)
 94436      (a : Matrix (Fin 2) (Fin 2) ℂ) :
 94437      0 ≤ (powersState l (aᴴ * a)).re := by
 94438    have hdiag : ∀ k : Fin 2, (aᴴ * a) k k
 94439        = ((Complex.normSq (a 0 k) + Complex.normSq (a 1 k) : ℝ) : ℂ) := by
 94440      intro k
 94441      rw [mul_apply, Fin.sum_univ_two, conjTranspose_apply, conjTranspose_apply]
 94442      rw [show (star (a 0 k) : ℂ) = conj (a 0 k) from rfl,
 94443        show (star (a 1 k) : ℂ) = conj (a 1 k) from rfl]
 94444      rw [← Complex.normSq_eq_conj_mul_self, ← Complex.normSq_eq_conj_mul_self]
 94445      push_cast
 94446      ring
 94447    rw [powersState_apply, hdiag 0, hdiag 1]
 94448    rw [← Complex.ofReal_mul, ← Complex.ofReal_mul, ← Complex.ofReal_add,
 94449      Complex.ofReal_re]
 94450    have hw0 : (0 : ℝ) ≤ l / (1 + l) := by positivity
 94451    have hw1 : (0 : ℝ) ≤ 1 / (1 + l) := by positivity
 94452    have hn1 : (0 : ℝ) ≤ Complex.normSq (a 0 0) := Complex.normSq_nonneg _
 94453    have hn2 : (0 : ℝ) ≤ Complex.normSq (a 1 0) := Complex.normSq_nonneg _
 94454    have hn3 : (0 : ℝ) ≤ Complex.normSq (a 0 1) := Complex.normSq_nonneg _
 94455    have hn4 : (0 : ℝ) ≤ Complex.normSq (a 1 1) := Complex.normSq_nonneg _
 94456    positivity
 94457  
 94458  /-! ## C — a testemunha de razão e a morte da tracialidade -/
 94459  
 94460  /-- a TESTEMUNHA DE RAZÃO: φ(ab) = r·φ(ba) — a assimetria modular medida. -/
 94461  def RatioWitness {n : Type} [Fintype n]
 94462      (ρ a b : Matrix n n ℂ) (r : ℝ) : Prop :=
 94463    trace (ρ * (a * b)) = (r : ℂ) * trace (ρ * (b * a))
 94464  
 94465  theorem powersState_single_diag (l : ℝ) (k : Fin 2) :
 94466      powersState l (single k k 1)
 94467        = (if k = 0 then ((l / (1 + l) : ℝ) : ℂ)
 94468           else ((1 / (1 + l) : ℝ) : ℂ)) := by
 94469    rw [powersState_apply]
 94470    by_cases hk : k = 0
 94471    · subst hk
 94472      rw [if_pos rfl, single_apply_same,
 94473        single_apply_of_ne _ _ _ _ _ (by decide :
 94474          ¬((0 : Fin 2) = 1 ∧ (0 : Fin 2) = 1)),
 94475        mul_one, mul_zero, add_zero]
 94476    · have hk1 : k = 1 := Fin.eq_one_of_ne_zero k hk
 94477      subst hk1
 94478      rw [if_neg (show ¬(1 : Fin 2) = 0 by decide), single_apply_same,
 94479        single_apply_of_ne _ _ _ _ _ (by decide :
 94480          ¬((1 : Fin 2) = 0 ∧ (1 : Fin 2) = 0)),
 94481        mul_one, mul_zero, zero_add]
 94482  
 94483  /-- [KERNEL] ★★ A TESTEMUNHA DE RAZÃO DO BLOCO: φ_λ(E₀₁E₁₀) = λ·φ_λ(E₁₀E₀₁)
 94484      — a assimetria λ é o dado modular do estado de Powers. -/
 94485  theorem powers_ratio_witness (l : ℝ) (hl : 0 < l) :
 94486      RatioWitness (powersDensity l) (single 0 1 1) (single 1 0 1) l := by
 94487    unfold RatioWitness
 94488    rw [single_mul_single_same, single_mul_single_same, one_mul]
 94489    have e0 : trace (powersDensity l * single (0 : Fin 2) (0 : Fin 2) (1 : ℂ))
 94490        = powersState l (single 0 0 1) := rfl
 94491    have e1 : trace (powersDensity l * single (1 : Fin 2) (1 : Fin 2) (1 : ℂ))
 94492        = powersState l (single 1 1 1) := rfl
 94493    rw [e0, e1, powersState_single_diag, powersState_single_diag,
 94494      if_pos (rfl : (0 : Fin 2) = 0), if_neg (show ¬(1 : Fin 2) = 0 by decide),
 94495      ← Complex.ofReal_mul, mul_one_div]
 94496  
 94497  /-- [KERNEL] ★★ λ ≠ 1 MATA A TRACIALIDADE: o estado de Powers não é traço. -/
 94498  theorem powersState_not_tracial (l : ℝ) (hl : 0 < l) (hne : l ≠ 1) :
 94499      ∃ a b : Matrix (Fin 2) (Fin 2) ℂ,
 94500        powersState l (a * b) ≠ powersState l (b * a) := by
 94501    have hpos : (1 : ℝ) + l ≠ 0 := by positivity
 94502    refine ⟨single 0 1 1, single 1 0 1, fun h => hne ?_⟩
 94503    have hab : powersState l (single (0 : Fin 2) 1 1 * single 1 (0 : Fin 2) 1)
 94504        = ((l / (1 + l) : ℝ) : ℂ) := by
 94505      rw [single_mul_single_same, one_mul, powersState_single_diag,
 94506        if_pos (rfl : (0 : Fin 2) = 0)]
 94507    have hba : powersState l (single (1 : Fin 2) 0 1 * single 0 (1 : Fin 2) 1)
 94508        = ((1 / (1 + l) : ℝ) : ℂ) := by
 94509      rw [single_mul_single_same, one_mul, powersState_single_diag,
 94510        if_neg (show ¬(1 : Fin 2) = 0 by decide)]
 94511    rw [hab, hba] at h
 94512    have h2 := Complex.ofReal_injective h
 94513    field_simp at h2
 94514    exact h2
 94515  
 94516  /-! ## D — o fluxo do bloco e seu autovetor -/
 94517  
 94518  theorem diagonal_mul_single_left {n : Type} [Fintype n] [DecidableEq n]
 94519      (d : n → ℂ) (i j : n) (c : ℂ) :
 94520      diagonal d * single i j c = single i j (d i * c) := by
 94521    ext a b
 94522    rw [diagonal_mul]
 94523    by_cases h : i = a ∧ j = b
 94524    · obtain ⟨ha, hb⟩ := h
 94525      subst ha; subst hb
 94526      rw [single_apply_same, single_apply_same]
 94527    · rw [single_apply_of_ne _ _ _ _ _ h, single_apply_of_ne _ _ _ _ _ h,
 94528        mul_zero]
 94529  
 94530  theorem single_mul_diagonal_right {n : Type} [Fintype n] [DecidableEq n]
 94531      (d : n → ℂ) (i j : n) (c : ℂ) :
 94532      single i j c * diagonal d = single i j (c * d j) := by
 94533    ext a b
 94534    rw [mul_diagonal]
 94535    by_cases h : i = a ∧ j = b
 94536    · obtain ⟨ha, hb⟩ := h
 94537      subst ha; subst hb
 94538      rw [single_apply_same, single_apply_same]
 94539    · rw [single_apply_of_ne _ _ _ _ _ h, single_apply_of_ne _ _ _ _ _ h,
 94540        zero_mul]
 94541  
 94542  /-- a inversa da densidade de Powers. -/
 94543  def powersDensityInv (l : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
 94544    diagonal fun i =>
 94545      if i = 0 then (((1 + l) / l : ℝ) : ℂ) else ((1 + l : ℝ) : ℂ)
 94546  
 94547  theorem powersDensity_mul_inv (l : ℝ) (hl : 0 < l) :
 94548      powersDensity l * powersDensityInv l = 1 := by
 94549    have hne : (1 : ℝ) + l ≠ 0 := by positivity
 94550    have hlne : l ≠ 0 := ne_of_gt hl
 94551    unfold powersDensity powersDensityInv
 94552    rw [diagonal_mul_diagonal]
 94553    have h : (fun i : Fin 2 =>
 94554        (if i = 0 then ((l / (1 + l) : ℝ) : ℂ) else ((1 / (1 + l) : ℝ) : ℂ))
 94555          * (if i = 0 then (((1 + l) / l : ℝ) : ℂ) else ((1 + l : ℝ) : ℂ)))
 94556        = fun _ => (1 : ℂ) := by
 94557      funext i
 94558      by_cases hi : i = 0
 94559      · rw [if_pos hi, if_pos hi, ← Complex.ofReal_mul,
 94560          show l / (1 + l) * ((1 + l) / l) = 1 by field_simp]
 94561        norm_num
 94562      · rw [if_neg hi, if_neg hi, ← Complex.ofReal_mul,
 94563          show 1 / (1 + l) * (1 + l) = 1 by field_simp]
 94564        norm_num
 94565    rw [h, diagonal_one]
 94566  
 94567  /-- o fluxo do bloco: σ(a) = ρ a ρ⁻¹. -/
 94568  def blockFlow (l : ℝ) (a : Matrix (Fin 2) (Fin 2) ℂ) :
 94569      Matrix (Fin 2) (Fin 2) ℂ :=
 94570    powersDensity l * a * powersDensityInv l
 94571  
 94572  /-- [KERNEL] ★ O AUTOVETOR DO FLUXO: σ(E₀₁) = λ·E₀₁ — o espectro modular
 94573      do bloco carrega exatamente a razão λ. -/
 94574  theorem blockFlow_eigen (l : ℝ) (hl : 0 < l) :
 94575      blockFlow l (single 0 1 1) = (l : ℂ) • single 0 1 1 := by
 94576    have hne : (1 : ℝ) + l ≠ 0 := by positivity
 94577    unfold blockFlow powersDensity powersDensityInv
 94578    rw [diagonal_mul_single_left, single_mul_diagonal_right, smul_single]
 94579    congr 1
 94580    rw [if_pos (rfl : (0 : Fin 2) = 0), if_neg (show ¬(1 : Fin 2) = 0 by decide),
 94581      mul_one, smul_eq_mul, mul_one, ← Complex.ofReal_mul,
 94582      show l / (1 + l) * (1 + l) = l by field_simp]
 94583  
 94584  /-! ## E — A LEI DA ESCADA: composição por Kronecker -/
 94585  
 94586  /-- [KERNEL] ★★★ TESTEMUNHAS DE RAZÃO COMPÕEM: o produto de Kronecker
 94587      multiplica as razões — a lei que constrói a escada. -/
 94588  theorem ratioWitness_kron {n m : Type} [Fintype n] [Fintype m]
 94589      {ρ₁ a₁ b₁ : Matrix n n ℂ} {ρ₂ a₂ b₂ : Matrix m m ℂ} {r₁ r₂ : ℝ}
 94590      (h₁ : RatioWitness ρ₁ a₁ b₁ r₁) (h₂ : RatioWitness ρ₂ a₂ b₂ r₂) :
 94591      RatioWitness (ρ₁ ⊗ₖ ρ₂) (a₁ ⊗ₖ a₂) (b₁ ⊗ₖ b₂) (r₁ * r₂) := by
 94592    unfold RatioWitness at h₁ h₂ ⊢
 94593    rw [← mul_kronecker_mul, ← mul_kronecker_mul, ← mul_kronecker_mul,
 94594      ← mul_kronecker_mul, trace_kronecker, trace_kronecker, h₁, h₂]
 94595    push_cast
 94596    ring
 94597  
 94598  /-- os índices da cadeia de N+1 blocos. -/
 94599  @[reducible] def chainIdx : ℕ → Type
 94600    | 0 => Fin 2
 94601    | N + 1 => chainIdx N × Fin 2
 94602  
 94603  instance chainIdx_fintype : ∀ N, Fintype (chainIdx N)
 94604    | 0 => inferInstanceAs (Fintype (Fin 2))
 94605    | (N + 1) =>
 94606        letI := chainIdx_fintype N
 94607        inferInstanceAs (Fintype (chainIdx N × Fin 2))
 94608  
 94609  instance chainIdx_deceq : ∀ N, DecidableEq (chainIdx N)
 94610    | 0 => inferInstanceAs (DecidableEq (Fin 2))
 94611    | (N + 1) =>
 94612        letI := chainIdx_deceq N
 94613        inferInstanceAs (DecidableEq (chainIdx N × Fin 2))
 94614  
 94615  /-- a densidade-produto da cadeia (o estado-produto de Araki–Woods, face finita). -/
 94616  def chainDensity (l : ℝ) : (N : ℕ) → Matrix (chainIdx N) (chainIdx N) ℂ
 94617    | 0 => powersDensity l
 94618    | N + 1 => chainDensity l N ⊗ₖ powersDensity l
 94619  
 94620  /-- a palavra ascendente ⊗E₀₁ e a descendente ⊗E₁₀. -/
 94621  def chainUp : (N : ℕ) → Matrix (chainIdx N) (chainIdx N) ℂ
 94622    | 0 => single 0 1 1
 94623    | N + 1 => chainUp N ⊗ₖ single 0 1 1
 94624  
 94625  def chainDown : (N : ℕ) → Matrix (chainIdx N) (chainIdx N) ℂ
 94626    | 0 => single 1 0 1
 94627    | N + 1 => chainDown N ⊗ₖ single 1 0 1
 94628  
 94629  /-- [KERNEL] ★★★ A ESCADA DE POWERS: a cadeia de N+1 blocos carrega a
 94630      testemunha de razão λ^(N+1) — a assimetria modular AMPLIFICA
 94631      exponencialmente com o comprimento da cadeia. -/
 94632  theorem powers_ladder (l : ℝ) (hl : 0 < l) :
 94633      ∀ N : ℕ, RatioWitness (chainDensity l N) (chainUp N) (chainDown N)
 94634        (l ^ (N + 1))
 94635    | 0 => by
 94636        have h := powers_ratio_witness l hl
 94637        rw [zero_add, pow_one]
 94638        exact h
 94639    | N + 1 => by
 94640        have h := ratioWitness_kron (powers_ladder l hl N) (powers_ratio_witness l hl)
 94641        rw [← pow_succ] at h
 94642        exact h
 94643  
 94644  /-! ## F — a morte assintótica: a marca de III -/
 94645  
 94646  /-- [KERNEL] ★★ a escada de razões MORRE: λ^N → 0 para λ ∈ (0,1). -/
 94647  theorem ratio_ladder_dies (l : ℝ) (hl0 : 0 ≤ l) (hl1 : l < 1) :
 94648      Filter.Tendsto (fun N : ℕ => l ^ N) Filter.atTop (nhds 0) :=
 94649    tendsto_pow_atTop_nhds_zero_of_lt_one hl0 hl1
 94650  
 94651  /-- [KERNEL] ★★★ A MARCA DE III: 0 pertence ao FECHO do espectro de razões
 94652      {λ^N} — a semente da S-invariante de Connes toca o zero. -/
 94653  theorem zero_mem_closure_ratio_spectrum (l : ℝ) (hl0 : 0 ≤ l) (hl1 : l < 1) :
 94654      (0 : ℝ) ∈ closure (Set.range fun N : ℕ => l ^ N) :=
 94655    mem_closure_of_tendsto (ratio_ladder_dies l hl0 hl1)
 94656      (Filter.Eventually.of_forall fun N => Set.mem_range_self N)
 94657  
 94658  /-- [KERNEL] ★★ NENHUM PISO TRACIAL SOBREVIVE À ESCADA: para todo c > 0
 94659      existe um comprimento N com razão λ^N < c — o terceiro assassino de
 94660      traço (o FLUXO-PRODUTO), na face finita. -/
 94661  theorem no_trace_floor (l : ℝ) (hl1 : l < 1) (c : ℝ) (hc : 0 < c) :
 94662      ∃ N : ℕ, l ^ N < c :=
 94663    exists_pow_lt_of_lt_one hc hl1
 94664  
 94665  end
 94666  
 94667  end TGLExt
 94668  ''',
 94669      "TGLExt/MixedLadder.lean":
 94670  r'''import TGLExt.PowersLadder
 94671  
 94672  set_option autoImplicit false
 94673  set_option linter.unusedSectionVars false
 94674  set_option linter.unusedVariables false
 94675  set_option maxHeartbeats 1000000
 94676  
 94677  /-!
 94678  # A MISTURA: a marca de III₁ — o reticulado de razões DENSO
 94679    [TGLExt — v125, o incremento 44 do programa SemifiniteAnalysis]
 94680  
 94681  A escada de Powers (v124) deu a UMA razão λ o seu reticulado λ^ℤ — a
 94682  assinatura de III_λ. O que separa III₁ de III_λ é a MISTURA: duas razões
 94683  INCOMENSURÁVEIS geram um espectro de razões DENSO — a S-invariante de
 94684  Connes preenche a semirreta inteira. Esta pedra prova essa marca:
 94685  
 94686  * ★★ `mixed_chain_ratio` — a cadeia MISTA (a blocos λ₁ ⊗ b blocos λ₂)
 94687    carrega a testemunha de razão λ₁^a·λ₂^b — as duas escadas COMPÕEM;
 94688  * ★★★ `mixed_log_dense` — SE log λ₁/log λ₂ é irracional, o subgrupo
 94689    aditivo gerado por {log λ₁, log λ₂} é DENSO em ℝ (dense_or_cyclic +
 94690    a exclusão do cíclico) — o espectro de razões em escala log toca
 94691    TODO ponto: A MARCA DE III₁ (vs o reticulado discreto de III_λ);
 94692  * ★★ `irrational_log_two_div_log_three` — λ₁ = 1/2 e λ₂ = 1/3 SÃO
 94693    incomensuráveis (2^b = 3^a é impossível: paridade);
 94694  * ★★★ `the_mixing_mark` — A MARCA HABITADA: o par concreto (1/2, 1/3)
 94695    gera espectro log-denso — III₁ tem testemunha finita de sua
 94696    assinatura espectral no kernel.
 94697  
 94698  O QUE RESTA (nomeado, sem véu): o FATOR — o limite indutivo fraco-*
 94699  da cadeia mista com o estado-produto (ITPFI; III₁ de Araki–Woods).
 94700  A assinatura espectral está provada; o objeto-limite é o programa.
 94701  
 94702  β jamais literal. Sem sorry, sem axiom.
 94703  -/
 94704  
 94705  namespace TGLExt
 94706  
 94707  open Kronecker Matrix
 94708  
 94709  noncomputable section
 94710  
 94711  /-! ## A — a cadeia mista: as duas escadas compõem -/
 94712  
 94713  /-- [KERNEL] ★★ A CADEIA MISTA: a blocos de razão λ₁ ⊗ b blocos de razão
 94714      λ₂ carregam a testemunha de razão λ₁^(a+1)·λ₂^(b+1) — as escadas
 94715      COMPÕEM por Kronecker. -/
 94716  theorem mixed_chain_ratio (l1 l2 : ℝ) (h1 : 0 < l1) (h2 : 0 < l2)
 94717      (a b : ℕ) :
 94718      RatioWitness (chainDensity l1 a ⊗ₖ chainDensity l2 b)
 94719        (chainUp a ⊗ₖ chainUp b) (chainDown a ⊗ₖ chainDown b)
 94720        (l1 ^ (a + 1) * l2 ^ (b + 1)) :=
 94721    ratioWitness_kron (powers_ladder l1 h1 a) (powers_ladder l2 h2 b)
 94722  
 94723  /-! ## B — a densidade: a marca de III₁ -/
 94724  
 94725  /-- [KERNEL] ★★★ A MARCA DE III₁: razões incomensuráveis geram espectro
 94726      log-DENSO em ℝ — a S-invariante toca todo ponto (vs o reticulado
 94727      discreto λ^ℤ de III_λ). -/
 94728  theorem mixed_log_dense (l1 l2 : ℝ)
 94729      (hirr : Irrational (Real.log l1 / Real.log l2))
 94730      (hl2 : Real.log l2 ≠ 0) :
 94731      Dense ((AddSubgroup.closure {Real.log l1, Real.log l2}
 94732        : AddSubgroup ℝ) : Set ℝ) := by
 94733    rcases AddSubgroup.dense_or_cyclic
 94734        (AddSubgroup.closure {Real.log l1, Real.log l2}) with hd | ⟨a, ha⟩
 94735    · exact hd
 94736    · exfalso
 94737      have m1 : Real.log l1 ∈ AddSubgroup.closure {Real.log l1, Real.log l2} :=
 94738        AddSubgroup.subset_closure (Set.mem_insert _ _)
 94739      have m2 : Real.log l2 ∈ AddSubgroup.closure {Real.log l1, Real.log l2} :=
 94740        AddSubgroup.subset_closure (Set.mem_insert_of_mem _ rfl)
 94741      rw [ha] at m1 m2
 94742      obtain ⟨m, hm⟩ := AddSubgroup.mem_closure_singleton.mp m1
 94743      obtain ⟨n, hn⟩ := AddSubgroup.mem_closure_singleton.mp m2
 94744      have hn0 : (n : ℝ) ≠ 0 := by
 94745        intro h0
 94746        apply hl2
 94747        rw [← hn, zsmul_eq_mul, h0, zero_mul]
 94748      have ha0 : a ≠ 0 := by
 94749        intro h0
 94750        apply hl2
 94751        rw [← hn, h0, smul_zero]
 94752      apply hirr
 94753      refine ⟨(m : ℚ) / (n : ℚ), ?_⟩
 94754      rw [← hm, ← hn, zsmul_eq_mul, zsmul_eq_mul]
 94755      push_cast
 94756      rw [mul_div_mul_right _ _ ha0]
 94757  
 94758  /-! ## C — o par concreto: 1/2 e 1/3 são incomensuráveis -/
 94759  
 94760  /-- [KERNEL] ★★ log 2 / log 3 é IRRACIONAL (2^b = 3^a é impossível). -/
 94761  theorem irrational_log_two_div_log_three :
 94762      Irrational (Real.log 2 / Real.log 3) := by
 94763    intro ⟨q, hq⟩
 94764    have hlog2 : (0 : ℝ) < Real.log 2 := Real.log_pos (by norm_num)
 94765    have hlog3 : (0 : ℝ) < Real.log 3 := Real.log_pos (by norm_num)
 94766    have hqpos : (0 : ℚ) < q := by
 94767      have : (0 : ℝ) < (q : ℝ) := by
 94768        rw [hq]
 94769        positivity
 94770      exact_mod_cast this
 94771    set a : ℕ := q.num.toNat with hadef
 94772    set b : ℕ := q.den with hbdef
 94773    have hb1 : 1 ≤ b := q.pos
 94774    have hnum : (q.num : ℝ) = (a : ℝ) := by
 94775      rw [hadef]
 94776      norm_cast
 94777      exact (Int.toNat_of_nonneg (le_of_lt (Rat.num_pos.mpr hqpos))).symm
 94778    have hcast : (q : ℝ) = (a : ℝ) / (b : ℝ) := by
 94779      rw [Rat.cast_def, hnum, hbdef]
 94780    have hbne : (b : ℝ) ≠ 0 := by positivity
 94781    have hkey : (b : ℝ) * Real.log 2 = (a : ℝ) * Real.log 3 := by
 94782      have h1 : Real.log 2 / Real.log 3 = (a : ℝ) / (b : ℝ) := by
 94783        rw [← hq, hcast]
 94784      field_simp at h1
 94785      linarith [h1]
 94786    have hlogs : Real.log ((2 : ℝ) ^ b) = Real.log ((3 : ℝ) ^ a) := by
 94787      rw [Real.log_pow, Real.log_pow, hkey]
 94788    have hreal : (2 : ℝ) ^ b = (3 : ℝ) ^ a := by
 94789      have h2 : (0 : ℝ) < (2 : ℝ) ^ b := by positivity
 94790      have h3 : (0 : ℝ) < (3 : ℝ) ^ a := by positivity
 94791      calc (2 : ℝ) ^ b = Real.exp (Real.log ((2 : ℝ) ^ b)) :=
 94792            (Real.exp_log h2).symm
 94793        _ = Real.exp (Real.log ((3 : ℝ) ^ a)) := by rw [hlogs]
 94794        _ = (3 : ℝ) ^ a := Real.exp_log h3
 94795    have hnat : (2 : ℕ) ^ b = 3 ^ a := by
 94796      have := hreal
 94797      push_cast at this
 94798      exact_mod_cast this
 94799    have heven : 2 ∣ 2 ^ b := dvd_pow_self 2 (by omega)
 94800    have hodd : ¬ 2 ∣ 3 ^ a := by
 94801      intro hdvd
 94802      have h3odd : Odd ((3 : ℕ) ^ a) := Odd.pow (by decide)
 94803      rw [Nat.odd_iff] at h3odd
 94804      omega
 94805    rw [hnat] at heven
 94806    exact hodd heven
 94807  
 94808  /-- [KERNEL] ★★★ A MARCA HABITADA: o par (1/2, 1/3) gera espectro de
 94809      razões log-DENSO — a assinatura de III₁ com testemunha concreta. -/
 94810  theorem the_mixing_mark :
 94811      Dense ((AddSubgroup.closure
 94812        {Real.log ((1 : ℝ) / 2), Real.log ((1 : ℝ) / 3)}
 94813        : AddSubgroup ℝ) : Set ℝ) := by
 94814    have h2 : Real.log ((1 : ℝ) / 2) = -Real.log 2 := by
 94815      rw [one_div, Real.log_inv]
 94816    have h3 : Real.log ((1 : ℝ) / 3) = -Real.log 3 := by
 94817      rw [one_div, Real.log_inv]
 94818    have hlog3 : (0 : ℝ) < Real.log 3 := Real.log_pos (by norm_num)
 94819    apply mixed_log_dense
 94820    · rw [h2, h3, neg_div_neg_eq]
 94821      exact irrational_log_two_div_log_three
 94822    · rw [h3]
 94823      exact neg_ne_zero.mpr (ne_of_gt hlog3)
 94824  
 94825  end
 94826  
 94827  end TGLExt
 94828  ''',
 94829      "TGLExt/ContinuumTT.lean":
 94830  r'''import TGLExt.MixedLadder
 94831  
 94832  set_option autoImplicit false
 94833  set_option linter.unusedSectionVars false
 94834  set_option linter.unusedVariables false
 94835  set_option maxHeartbeats 1000000
 94836  
 94837  /-!
 94838  # O SETOR TT NO CONTÍNUO: ondas de spin-2 sem fantasma, com perfil arbitrário
 94839    [TGLExt — v125, o incremento 45 do programa SemifiniteAnalysis]
 94840  
 94841  O v75 fechou a face FINITA do spin-2 (hélice dupla ±2; TT positivo; duas
 94842  polarizações) e nomeou a honestidade: "Fierz–Pauli EL e ghost-freedom
 94843  pleno pedem o contínuo". O v114 construiu a onda no contínuo (d'Alembert
 94844  para qualquer perfil C²). Esta pedra SOLDA as duas: o setor TT de ondas
 94845  planas no CONTÍNUO, sobre o η da casa (diag(1,−1,−1,−1)):
 94846  
 94847  * `epsTT a b` — a polarização TT geral (a·ε₊ + b·ε×, o plano 2-dim);
 94848    ★ `epsTT_traceless` (η-traço zero) + ★ `epsTT_transverse` (suporte
 94849    transversal ao cone x₁−x₀);
 94850  * ★★ `pd_pd_scaled` — a segunda derivada da onda escalada: ∂ᵢ∂ⱼ(c·w∘L)
 94851    = c·L(eᵢ)L(eⱼ)·w″ — a REDUÇÃO ALGÉBRICA de todo o cálculo;
 94852  * ★★★ `tt_ricci_zero` — A ONDA TT RESOLVE O VÁCUO LINEARIZADO: o Ricci
 94853    linearizado da onda h_{μν} = ε_{μν}·w(x₁−x₀) é ZERO em toda parte,
 94854    para QUALQUER perfil C² — spin-2 SEM MASSA no contínuo (Fierz–Pauli
 94855    no setor de ondas planas);
 94856  * ★★ `tt_component_wave` — cada componente satisfaz ∂₀²h = ∂₁²h
 94857    (a onda do v114, componente a componente);
 94858  * ★★ `tt_kinetic_nonneg` + ★★★ `tt_kinetic_pos` — SEM FANTASMA: a
 94859    densidade cinética do setor TT é ≥ 0 sempre, e > 0 onde a onda vive
 94860    ((a,b) ≠ 0 e w′ ≠ 0) — a forma cinética é positiva-definida no
 94861    plano das polarizações.
 94862  
 94863  HONESTIDADE (nomeada, sem véu): este é o setor de ONDAS PLANAS; o
 94864  ghost-freedom para perturbações GERAIS (decomposição completa) e a
 94865  ausência de anomalias relevantes seguem ABERTOS — os flags de física
 94866  do gate NÃO se movem por esta pedra. A imobilidade é a credibilidade.
 94867  
 94868  β jamais literal. Sem sorry, sem axiom.
 94869  -/
 94870  
 94871  namespace TGLExt
 94872  
 94873  noncomputable section
 94874  
 94875  /-! ## A — o η diagonal da casa e a polarização TT -/
 94876  
 94877  /-- a diagonal do η da casa: diag(1,−1,−1,−1). -/
 94878  def etaDiag : Fin 4 → ℝ := fun i => if i = 0 then 1 else -1
 94879  
 94880  theorem eta4_eq_diagonal_etaDiag : eta4 = Matrix.diagonal etaDiag := by
 94881    unfold eta4 etaDiag
 94882    congr 1
 94883    funext i
 94884    fin_cases i <;> simp
 94885  
 94886  /-- a polarização TT geral: a·ε₊ + b·ε× no plano (2,3). -/
 94887  def epsTT (a b : ℝ) : Fin 4 → Fin 4 → ℝ := fun μ ν =>
 94888    if μ = 2 ∧ ν = 2 then a
 94889    else if μ = 3 ∧ ν = 3 then -a
 94890    else if (μ = 2 ∧ ν = 3) ∨ (μ = 3 ∧ ν = 2) then b
 94891    else 0
 94892  
 94893  theorem epsTT_symm (a b : ℝ) (μ ν : Fin 4) :
 94894      epsTT a b μ ν = epsTT a b ν μ := by
 94895    unfold epsTT
 94896    fin_cases μ <;> fin_cases ν <;> norm_num [Fin.ext_iff]
 94897  
 94898  /-- [KERNEL] ★ η-traço ZERO: Σ η^γγ ε_γγ = 0. -/
 94899  theorem epsTT_traceless (a b : ℝ) :
 94900      (∑ γ : Fin 4, etaDiag γ * epsTT a b γ γ) = 0 := by
 94901    unfold etaDiag epsTT
 94902    rw [Fin.sum_univ_four]
 94903    norm_num [Fin.ext_iff]
 94904  
 94905  /-- [KERNEL] ★ TRANSVERSAL ao cone: as linhas 0 e 1 são nulas. -/
 94906  theorem epsTT_transverse (a b : ℝ) (ν : Fin 4) :
 94907      epsTT a b 0 ν = 0 ∧ epsTT a b 1 ν = 0 := by
 94908    unfold epsTT
 94909    fin_cases ν <;> norm_num [Fin.ext_iff]
 94910  
 94911  /-! ## B — a onda TT e a redução algébrica das derivadas -/
 94912  
 94913  /-- a onda TT: h_{μν}(x) = ε_{μν}·w(x₁ − x₀). -/
 94914  def ttWave (a b : ℝ) (w : ℝ → ℝ) (μ ν : Fin 4) : (Fin 4 → ℝ) → ℝ :=
 94915    fun x => epsTT a b μ ν * lightWave w x
 94916  
 94917  /-- [KERNEL] ★★ a REDUÇÃO: ∂ⱼ(c·w∘L) = c·L(eⱼ)·w′∘L, como FUNÇÃO. -/
 94918  theorem pd_scaled_fun (c : ℝ) (w w' : ℝ → ℝ)
 94919      (hw : ∀ u, HasDerivAt w (w' u) u) (j : Fin 4) :
 94920      pd j (fun y => c * lightWave w y)
 94921        = fun y => c * lightCone (Pi.single j 1) * lightWave w' y := by
 94922    funext y
 94923    unfold pd
 94924    have hf : HasFDerivAt (fun z => c * lightWave w z)
 94925        (c • ((w' (lightCone y)) • (lightCone : (Fin 4 → ℝ) →L[ℝ] ℝ))) y := by
 94926      have hbase : HasFDerivAt (lightWave w)
 94927          ((w' (lightCone y)) • (lightCone : (Fin 4 → ℝ) →L[ℝ] ℝ)) y :=
 94928        (hw (lightCone y)).comp_hasFDerivAt y lightCone.hasFDerivAt
 94929      exact hbase.const_smul c
 94930    rw [hf.fderiv]
 94931    unfold lightWave
 94932    simp [smul_eq_mul]
 94933    ring
 94934  
 94935  /-- [KERNEL] ★★ a SEGUNDA REDUÇÃO: ∂ᵢ∂ⱼ(c·w∘L) = c·L(eⱼ)L(eᵢ)·w″∘L. -/
 94936  theorem pd_pd_scaled (c : ℝ) (w w' w'' : ℝ → ℝ)
 94937      (hw : ∀ u, HasDerivAt w (w' u) u)
 94938      (hw' : ∀ u, HasDerivAt w' (w'' u) u) (i j : Fin 4) (x : Fin 4 → ℝ) :
 94939      pd i (pd j (fun y => c * lightWave w y)) x
 94940        = c * lightCone (Pi.single j 1) * lightCone (Pi.single i 1)
 94941          * w'' (lightCone x) := by
 94942    rw [pd_scaled_fun c w w' hw j]
 94943    have h2 := pd_scaled_fun (c * lightCone (Pi.single j 1)) w' w'' hw' i
 94944    have h3 := congrFun h2 x
 94945    rw [h3]
 94946    unfold lightWave
 94947    ring
 94948  
 94949  theorem lightCone_single_two :
 94950      lightCone (Pi.single (2 : Fin 4) 1) = 0 := by
 94951    rw [lightCone_apply]
 94952    simp
 94953  
 94954  theorem lightCone_single_three :
 94955      lightCone (Pi.single (3 : Fin 4) 1) = 0 := by
 94956    rw [lightCone_apply]
 94957    simp
 94958  
 94959  /-! ## C — o Ricci linearizado e o VÁCUO -/
 94960  
 94961  /-- o Ricci linearizado sobre o fundo plano (η diagonal da casa):
 94962      R⁽¹⁾_{μν} = ½[Σ_α η^αα(∂_α∂_μ h_{αν} + ∂_α∂_ν h_{αμ} − ∂_α∂_α h_{μν})
 94963      − ∂_μ∂_ν(Σ_γ η^γγ h_{γγ})]. -/
 94964  def linRicci (h : Fin 4 → Fin 4 → ((Fin 4 → ℝ) → ℝ)) (μ ν : Fin 4)
 94965      (x : Fin 4 → ℝ) : ℝ :=
 94966    (∑ α : Fin 4, etaDiag α *
 94967      (pd α (pd μ (h α ν)) x + pd α (pd ν (h α μ)) x
 94968        - pd α (pd α (h μ ν)) x)) / 2
 94969    - pd μ (pd ν (fun y => ∑ γ : Fin 4, etaDiag γ * h γ γ y)) x / 2
 94970  
 94971  /-- [KERNEL] ★★★ A ONDA TT RESOLVE O VÁCUO LINEARIZADO: R⁽¹⁾ = 0 em toda
 94972      parte, para QUALQUER perfil C² — spin-2 sem massa no contínuo. -/
 94973  theorem tt_ricci_zero (a b : ℝ) (w w' w'' : ℝ → ℝ)
 94974      (hw : ∀ u, HasDerivAt w (w' u) u)
 94975      (hw' : ∀ u, HasDerivAt w' (w'' u) u) (μ ν : Fin 4) (x : Fin 4 → ℝ) :
 94976      linRicci (ttWave a b w) μ ν x = 0 := by
 94977    unfold linRicci ttWave
 94978    have hpp : ∀ (c : ℝ) (i j : Fin 4),
 94979        pd i (pd j (fun y => c * lightWave w y)) x
 94980          = c * lightCone (Pi.single j 1) * lightCone (Pi.single i 1)
 94981            * w'' (lightCone x) :=
 94982      fun c i j => pd_pd_scaled c w w' w'' hw hw' i j x
 94983    have htr : (fun y => ∑ γ : Fin 4, etaDiag γ * (epsTT a b γ γ * lightWave w y))
 94984        = fun y => (0 : ℝ) * lightWave w y := by
 94985      funext y
 94986      rw [Fin.sum_univ_four]
 94987      unfold etaDiag epsTT
 94988      norm_num [Fin.ext_iff]
 94989    rw [Fin.sum_univ_four]
 94990    rw [hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp]
 94991    rw [htr, hpp 0 μ ν]
 94992    fin_cases μ <;> fin_cases ν <;>
 94993      · norm_num [epsTT, etaDiag, lightCone_apply, Pi.single_apply, Fin.ext_iff]
 94994        try ring
 94995  
 94996  /-- [KERNEL] ★★ cada componente é ONDA: ∂₀²h_{μν} = ∂₁²h_{μν}. -/
 94997  theorem tt_component_wave (a b : ℝ) (w w' w'' : ℝ → ℝ)
 94998      (hw : ∀ u, HasDerivAt w (w' u) u)
 94999      (hw' : ∀ u, HasDerivAt w' (w'' u) u) (μ ν : Fin 4) (x : Fin 4 → ℝ) :
 95000      pd 0 (pd 0 (ttWave a b w μ ν)) x = pd 1 (pd 1 (ttWave a b w μ ν)) x := by
 95001    unfold ttWave
 95002    rw [pd_pd_scaled (epsTT a b μ ν) w w' w'' hw hw' 0 0 x,
 95003      pd_pd_scaled (epsTT a b μ ν) w w' w'' hw hw' 1 1 x,
 95004      lightCone_single_zero, lightCone_single_one]
 95005    ring
 95006  
 95007  /-! ## D — SEM FANTASMA: a cinética do setor TT -/
 95008  
 95009  /-- a densidade cinética do setor TT: Σ_{μν} (∂₀ h_{μν})². -/
 95010  def ttKinetic (a b : ℝ) (w : ℝ → ℝ) (x : Fin 4 → ℝ) : ℝ :=
 95011    ∑ μ : Fin 4, ∑ ν : Fin 4, (pd 0 (ttWave a b w μ ν) x) ^ 2
 95012  
 95013  theorem ttKinetic_eval (a b : ℝ) (w w' : ℝ → ℝ)
 95014      (hw : ∀ u, HasDerivAt w (w' u) u) (x : Fin 4 → ℝ) :
 95015      ttKinetic a b w x = 2 * (a ^ 2 + b ^ 2) * (w' (lightCone x)) ^ 2 := by
 95016    unfold ttKinetic ttWave
 95017    have hp : ∀ μ ν : Fin 4, pd 0 (fun y => epsTT a b μ ν * lightWave w y) x
 95018        = epsTT a b μ ν * lightCone (Pi.single (0 : Fin 4) 1)
 95019          * lightWave w' x :=
 95020      fun μ ν => congrFun (pd_scaled_fun (epsTT a b μ ν) w w' hw 0) x
 95021    simp only [hp, lightCone_single_zero]
 95022    rw [Fin.sum_univ_four]
 95023    simp only [Fin.sum_univ_four]
 95024    unfold epsTT lightWave
 95025    norm_num [Fin.ext_iff]
 95026    try ring
 95027  
 95028  /-- [KERNEL] ★★ SEM FANTASMA (≥): a cinética TT nunca é negativa. -/
 95029  theorem tt_kinetic_nonneg (a b : ℝ) (w w' : ℝ → ℝ)
 95030      (hw : ∀ u, HasDerivAt w (w' u) u) (x : Fin 4 → ℝ) :
 95031      0 ≤ ttKinetic a b w x := by
 95032    rw [ttKinetic_eval a b w w' hw x]
 95033    positivity
 95034  
 95035  /-- [KERNEL] ★★★ SEM FANTASMA (>): onde a onda vive ((a,b) ≠ 0, w′ ≠ 0),
 95036      a cinética é ESTRITAMENTE positiva — nenhum modo de norma negativa
 95037      no plano das polarizações. -/
 95038  theorem tt_kinetic_pos (a b : ℝ) (w w' : ℝ → ℝ)
 95039      (hw : ∀ u, HasDerivAt w (w' u) u) (x : Fin 4 → ℝ)
 95040      (hab : a ≠ 0 ∨ b ≠ 0) (hwx : w' (lightCone x) ≠ 0) :
 95041      0 < ttKinetic a b w x := by
 95042    rw [ttKinetic_eval a b w w' hw x]
 95043    have hsq : (0 : ℝ) < a ^ 2 + b ^ 2 := by
 95044      rcases hab with ha | hb
 95045      · have h1 : (0 : ℝ) < a ^ 2 := by positivity
 95046        nlinarith [sq_nonneg b]
 95047      · have h1 : (0 : ℝ) < b ^ 2 := by positivity
 95048        nlinarith [sq_nonneg a]
 95049    have hw2 : (0 : ℝ) < (w' (lightCone x)) ^ 2 := by positivity
 95050    positivity
 95051  
 95052  end
 95053  
 95054  end TGLExt
 95055  ''',
 95056      "TGLExt/ColimitSeed.lean":
 95057  r'''import TGLExt.ContinuumTT
 95058  
 95059  set_option autoImplicit false
 95060  set_option linter.unusedSectionVars false
 95061  set_option linter.unusedVariables false
 95062  set_option maxHeartbeats 1000000
 95063  
 95064  /-!
 95065  # A TORRE DO FATOR: o colimite ITPFI começa — o objeto, não mais a assinatura
 95066    [TGLExt — v126, o incremento 46 do programa SemifiniteAnalysis]
 95067  
 95068  A v124 construiu a escada; a v125 provou a marca de III₁. O que resta é
 95069  O OBJETO: o fator ITPFI — o limite da torre M₂ ⊂ M₄ ⊂ M₈ ⊂ … com o
 95070  estado-produto. Esta pedra constrói a TORRE INTEIRA e prova que ela é
 95071  um sistema dirigido de *-álgebras com estado COERENTE:
 95072  
 95073  * `towerStep` — o degrau a ↦ a ⊗ₖ 1: *-homomorfismo UNITAL e INJETIVO
 95074    (`towerStep_mul`, `towerStep_star`, `towerStep_one`,
 95075    `towerStep_injective`) — a inclusão M_{2^N} ↪ M_{2^{N+1}};
 95076  * `chainState` — o estado-produto em cada andar;
 95077    ★★★ `chainState_towerStep` — A COERÊNCIA: φ_{N+1}(a⊗1) = φ_N(a) —
 95078    o estado-produto é UM SÓ estado na torre inteira (a condição exata
 95079    da construção de Araki–Woods);
 95080  * ★★ `ratio_persists_up_tower` — A ASSIMETRIA SOBE INALTERADA: toda
 95081    testemunha de razão r no andar N persiste com a MESMA razão r em
 95082    todos os andares acima — o dado modular é estável no colimite.
 95083  
 95084  O QUE RESTA (nomeado, sem véu): o FECHO — completar a torre na
 95085  representação GNS do estado coerente e tomar o fecho fraco-* (o fator
 95086  de von Neumann). A torre, o estado e a estabilidade modular estão em
 95087  kernel; o fecho é o programa.
 95088  
 95089  β jamais literal. Sem sorry, sem axiom.
 95090  -/
 95091  
 95092  namespace TGLExt
 95093  
 95094  open Kronecker Matrix
 95095  
 95096  noncomputable section
 95097  
 95098  /-! ## A — o degrau da torre: *-homomorfismo unital injetivo -/
 95099  
 95100  /-- o degrau: a ↦ a ⊗ₖ 1 (a inclusão M_{2^N} ↪ M_{2^{N+1}}). -/
 95101  def towerStep {N : ℕ} (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 95102      Matrix (chainIdx (N + 1)) (chainIdx (N + 1)) ℂ :=
 95103    a ⊗ₖ (1 : Matrix (Fin 2) (Fin 2) ℂ)
 95104  
 95105  /-- [KERNEL] ★ o degrau é UNITAL. -/
 95106  theorem towerStep_one (N : ℕ) :
 95107      towerStep (1 : Matrix (chainIdx N) (chainIdx N) ℂ) = 1 := by
 95108    unfold towerStep
 95109    exact one_kronecker_one
 95110  
 95111  /-- [KERNEL] ★★ o degrau é MULTIPLICATIVO: a torre é de álgebras. -/
 95112  theorem towerStep_mul {N : ℕ}
 95113      (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 95114      towerStep (a * b) = towerStep a * towerStep b := by
 95115    unfold towerStep
 95116    rw [show (1 : Matrix (Fin 2) (Fin 2) ℂ) = 1 * 1 by rw [one_mul]]
 95117    rw [mul_kronecker_mul]
 95118    rw [one_mul]
 95119  
 95120  /-- [KERNEL] ★★ o degrau respeita a ESTRELA: *-homomorfismo. -/
 95121  theorem towerStep_star {N : ℕ}
 95122      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 95123      towerStep aᴴ = (towerStep a)ᴴ := by
 95124    unfold towerStep
 95125    rw [conjTranspose_kronecker]
 95126    rw [conjTranspose_one]
 95127  
 95128  /-- [KERNEL] ★★ o degrau é INJETIVO: nada se perde subindo a torre. -/
 95129  theorem towerStep_injective (N : ℕ) :
 95130      Function.Injective (towerStep (N := N)) := by
 95131    intro a b h
 95132    ext i j
 95133    have h2 := congrFun (congrFun h (i, 0)) (j, 0)
 95134    unfold towerStep at h2
 95135    rw [kronecker_apply, kronecker_apply, one_apply_eq] at h2
 95136    rw [mul_one, mul_one] at h2
 95137    exact h2
 95138  
 95139  /-! ## B — o estado coerente da torre -/
 95140  
 95141  /-- o estado-produto no andar N da torre. -/
 95142  def chainState (l : ℝ) (N : ℕ)
 95143      (a : Matrix (chainIdx N) (chainIdx N) ℂ) : ℂ :=
 95144    trace (chainDensity l N * a)
 95145  
 95146  /-- [KERNEL] ★★★ A COERÊNCIA: φ_{N+1}(a ⊗ 1) = φ_N(a) — o estado-produto
 95147      é UM SÓ estado na torre inteira (a condição de Araki–Woods). -/
 95148  theorem chainState_towerStep (l : ℝ) (hl : 0 < l) {N : ℕ}
 95149      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 95150      chainState l (N + 1) (towerStep a) = chainState l N a := by
 95151    unfold chainState towerStep
 95152    rw [show chainDensity l (N + 1)
 95153        = chainDensity l N ⊗ₖ powersDensity l from rfl]
 95154    rw [← mul_kronecker_mul, trace_kronecker]
 95155    have h1 : trace (powersDensity l * 1) = 1 := by
 95156      rw [mul_one]
 95157      have h2 := powersState_one l hl
 95158      rw [powersState_apply] at h2
 95159      unfold powersDensity
 95160      rw [trace, Fin.sum_univ_two, diag_apply, diag_apply,
 95161        diagonal_apply_eq, diagonal_apply_eq,
 95162        if_pos (rfl : (0 : Fin 2) = 0),
 95163        if_neg (show ¬(1 : Fin 2) = 0 by decide)]
 95164      rw [one_apply_eq, one_apply_eq, mul_one, mul_one] at h2
 95165      exact h2
 95166    rw [h1, mul_one]
 95167  
 95168  /-- [KERNEL] ★ o estado da torre é normalizado em TODO andar. -/
 95169  theorem chainState_one (l : ℝ) (hl : 0 < l) :
 95170      ∀ N : ℕ, chainState l N (1 : Matrix (chainIdx N) (chainIdx N) ℂ) = 1
 95171    | 0 => by
 95172        unfold chainState
 95173        have h2 := powersState_one l hl
 95174        unfold powersState at h2
 95175        exact h2
 95176    | N + 1 => by
 95177        have h := chainState_towerStep l hl
 95178          (1 : Matrix (chainIdx N) (chainIdx N) ℂ)
 95179        rw [towerStep_one] at h
 95180        rw [h]
 95181        exact chainState_one l hl N
 95182  
 95183  /-! ## C — a assimetria sobe a torre inalterada -/
 95184  
 95185  /-- [KERNEL] ★ a testemunha TRIVIAL no bloco novo: razão 1 em (1,1). -/
 95186  theorem trivial_ratio_witness {n : Type} [Fintype n] [DecidableEq n]
 95187      (ρ : Matrix n n ℂ) :
 95188      RatioWitness ρ (1 : Matrix n n ℂ) (1 : Matrix n n ℂ) 1 := by
 95189    unfold RatioWitness
 95190    rw [Complex.ofReal_one, one_mul, one_mul]
 95191  
 95192  /-- [KERNEL] ★★ A ASSIMETRIA SOBE A TORRE INALTERADA: toda testemunha de
 95193      razão r no andar N persiste com a MESMA razão no andar N+1 — o dado
 95194      modular é ESTÁVEL no colimite. -/
 95195  theorem ratio_persists_up_tower (l : ℝ) {N : ℕ}
 95196      {ρ a b : Matrix (chainIdx N) (chainIdx N) ℂ} {r : ℝ}
 95197      (h : RatioWitness ρ a b r) :
 95198      RatioWitness (ρ ⊗ₖ powersDensity l) (towerStep a) (towerStep b) r := by
 95199    have h2 := ratioWitness_kron h (trivial_ratio_witness (powersDensity l))
 95200    rw [mul_one] at h2
 95201    exact h2
 95202  
 95203  end
 95204  
 95205  end TGLExt
 95206  ''',
 95207      "TGLExt/TTSuperposition.lean":
 95208  r'''import TGLExt.ColimitSeed
 95209  
 95210  set_option autoImplicit false
 95211  set_option linter.unusedSectionVars false
 95212  set_option linter.unusedVariables false
 95213  set_option maxHeartbeats 1000000
 95214  
 95215  /-!
 95216  # A SUPERPOSIÇÃO TT: o espaço de soluções é um ESPAÇO — não uma onda só
 95217    [TGLExt — v126, o incremento 47 do programa SemifiniteAnalysis]
 95218  
 95219  A v125 provou que UMA onda TT resolve o vácuo linearizado. A física dos
 95220  flags pede mais: o SETOR — perturbações gerais. Esta pedra dá o passo
 95221  estrutural: a SUPERPOSIÇÃO de ondas TT com polarizações E perfis
 95222  INDEPENDENTES também resolve — o conjunto-solução é fechado por soma,
 95223  um subespaço vetorial de perturbações:
 95224  
 95225  * ★★ `pd_scaled_fun_add` — a derivada distribui sobre o par de ondas
 95226    (HasFDerivAt.add na redução algébrica);
 95227  * ★★★ `tt_superposition_ricci_zero` — a soma de DUAS ondas TT quaisquer
 95228    (polarizações (a,b) e (a′,b′) independentes; perfis C² w e v
 95229    independentes) resolve o vácuo linearizado em toda parte — por
 95230    indução evidente, todo o SPAN das ondas TT resolve.
 95231  
 95232  HONESTIDADE (nomeada): superposições ao longo do MESMO cone; direções
 95233  múltiplas de propagação e a decomposição completa de perturbações
 95234  gerais seguem ABERTAS; os 5 flags de física do gate NÃO se movem.
 95235  
 95236  β jamais literal. Sem sorry, sem axiom.
 95237  -/
 95238  
 95239  namespace TGLExt
 95240  
 95241  noncomputable section
 95242  
 95243  /-! ## A — a derivada do par -/
 95244  
 95245  /-- [KERNEL] ★★ a derivada distribui sobre o par de ondas escaladas. -/
 95246  theorem pd_scaled_fun_add (c₁ c₂ : ℝ) (w w' v v' : ℝ → ℝ)
 95247      (hw : ∀ u, HasDerivAt w (w' u) u)
 95248      (hv : ∀ u, HasDerivAt v (v' u) u) (j : Fin 4) :
 95249      pd j (fun y => c₁ * lightWave w y + c₂ * lightWave v y)
 95250        = fun y => c₁ * lightCone (Pi.single j 1) * lightWave w' y
 95251          + c₂ * lightCone (Pi.single j 1) * lightWave v' y := by
 95252    funext y
 95253    unfold pd
 95254    have hf : HasFDerivAt
 95255        (fun z => c₁ * lightWave w z + c₂ * lightWave v z)
 95256        ((c₁ • ((w' (lightCone y)) • (lightCone : (Fin 4 → ℝ) →L[ℝ] ℝ)))
 95257          + (c₂ • ((v' (lightCone y)) • (lightCone : (Fin 4 → ℝ) →L[ℝ] ℝ)))) y := by
 95258      have h1 : HasFDerivAt (fun z => c₁ * lightWave w z)
 95259          (c₁ • ((w' (lightCone y)) • (lightCone : (Fin 4 → ℝ) →L[ℝ] ℝ))) y :=
 95260        (((hw (lightCone y)).comp_hasFDerivAt y lightCone.hasFDerivAt).const_smul c₁)
 95261      have h2 : HasFDerivAt (fun z => c₂ * lightWave v z)
 95262          (c₂ • ((v' (lightCone y)) • (lightCone : (Fin 4 → ℝ) →L[ℝ] ℝ))) y :=
 95263        (((hv (lightCone y)).comp_hasFDerivAt y lightCone.hasFDerivAt).const_smul c₂)
 95264      exact h1.add h2
 95265    rw [hf.fderiv]
 95266    unfold lightWave
 95267    simp [smul_eq_mul]
 95268    ring
 95269  
 95270  /-- [KERNEL] ★★ a segunda derivada do par: a redução completa. -/
 95271  theorem pd_pd_pair (c₁ c₂ : ℝ) (w w' w'' v v' v'' : ℝ → ℝ)
 95272      (hw : ∀ u, HasDerivAt w (w' u) u)
 95273      (hw' : ∀ u, HasDerivAt w' (w'' u) u)
 95274      (hv : ∀ u, HasDerivAt v (v' u) u)
 95275      (hv' : ∀ u, HasDerivAt v' (v'' u) u) (i j : Fin 4) (x : Fin 4 → ℝ) :
 95276      pd i (pd j (fun y => c₁ * lightWave w y + c₂ * lightWave v y)) x
 95277        = c₁ * lightCone (Pi.single j 1) * lightCone (Pi.single i 1)
 95278            * w'' (lightCone x)
 95279          + c₂ * lightCone (Pi.single j 1) * lightCone (Pi.single i 1)
 95280            * v'' (lightCone x) := by
 95281    rw [pd_scaled_fun_add c₁ c₂ w w' v v' hw hv j]
 95282    have h2 := pd_scaled_fun_add (c₁ * lightCone (Pi.single j 1))
 95283      (c₂ * lightCone (Pi.single j 1)) w' w'' v' v'' hw' hv' i
 95284    have h3 := congrFun h2 x
 95285    rw [h3]
 95286    unfold lightWave
 95287    ring
 95288  
 95289  /-! ## B — a superposição resolve o vácuo -/
 95290  
 95291  /-- o par de ondas TT: polarizações e perfis INDEPENDENTES. -/
 95292  def ttPair (a b a' b' : ℝ) (w v : ℝ → ℝ) (μ ν : Fin 4) :
 95293      (Fin 4 → ℝ) → ℝ :=
 95294    fun y => epsTT a b μ ν * lightWave w y + epsTT a' b' μ ν * lightWave v y
 95295  
 95296  /-- [KERNEL] ★★★ A SUPERPOSIÇÃO RESOLVE: a soma de duas ondas TT
 95297      quaisquer (polarizações e perfis independentes) tem Ricci
 95298      linearizado ZERO em toda parte — o conjunto-solução é um ESPAÇO. -/
 95299  theorem tt_superposition_ricci_zero (a b a' b' : ℝ)
 95300      (w w' w'' v v' v'' : ℝ → ℝ)
 95301      (hw : ∀ u, HasDerivAt w (w' u) u)
 95302      (hw' : ∀ u, HasDerivAt w' (w'' u) u)
 95303      (hv : ∀ u, HasDerivAt v (v' u) u)
 95304      (hv' : ∀ u, HasDerivAt v' (v'' u) u) (μ ν : Fin 4) (x : Fin 4 → ℝ) :
 95305      linRicci (ttPair a b a' b' w v) μ ν x = 0 := by
 95306    unfold linRicci ttPair
 95307    have hpp : ∀ (c₁ c₂ : ℝ) (i j : Fin 4),
 95308        pd i (pd j (fun y => c₁ * lightWave w y + c₂ * lightWave v y)) x
 95309          = c₁ * lightCone (Pi.single j 1) * lightCone (Pi.single i 1)
 95310              * w'' (lightCone x)
 95311            + c₂ * lightCone (Pi.single j 1) * lightCone (Pi.single i 1)
 95312              * v'' (lightCone x) :=
 95313      fun c₁ c₂ i j => pd_pd_pair c₁ c₂ w w' w'' v v' v'' hw hw' hv hv' i j x
 95314    have htr : (fun y => ∑ γ : Fin 4, etaDiag γ *
 95315        (epsTT a b γ γ * lightWave w y + epsTT a' b' γ γ * lightWave v y))
 95316        = fun y => (0 : ℝ) * lightWave w y + (0 : ℝ) * lightWave v y := by
 95317      funext y
 95318      rw [Fin.sum_univ_four]
 95319      unfold etaDiag epsTT
 95320      norm_num [Fin.ext_iff]
 95321      ring
 95322    rw [Fin.sum_univ_four]
 95323    rw [hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp]
 95324    rw [htr, hpp 0 0 μ ν]
 95325    fin_cases μ <;> fin_cases ν <;>
 95326      · norm_num [epsTT, etaDiag, lightCone_apply, Pi.single_apply, Fin.ext_iff]
 95327        try ring
 95328  
 95329  end
 95330  
 95331  end TGLExt
 95332  ''',
 95333      "TGLExt/GNSTower.lean":
 95334  r'''import TGLExt.TTSuperposition
 95335  
 95336  set_option autoImplicit false
 95337  set_option linter.unusedSectionVars false
 95338  set_option linter.unusedVariables false
 95339  set_option maxHeartbeats 1000000
 95340  
 95341  /-!
 95342  # A TORRE GNS: o pré-Hilbert do fator, com inclusões ISOMÉTRICAS
 95343    [TGLExt — v127, o incremento 48 do programa SemifiniteAnalysis]
 95344  
 95345  A v126 deu a torre com estado coerente. O FECHO pede a representação
 95346  GNS: o produto interno ⟨a,b⟩_φ = φ(a†b) em cada andar, e a prova de que
 95347  os degraus PRESERVAM o produto — a torre GNS é isométrica, o pré-Hilbert
 95348  do fator com um único completamento à frente:
 95349  
 95350  * `chainDensity_diag_nonneg` — a densidade da torre é DIAGONAL com
 95351    entradas reais ≥ 0 (indução por Kronecker de diagonais);
 95352  * ★★ `chainState_positive` — o estado é POSITIVO em TODO andar:
 95353    Re φ_N(a†a) ≥ 0 — a positividade sobe a torre inteira;
 95354  * `gnsInner` — o produto GNS ⟨a,b⟩ = φ(a†b); ★ aditivo à direita
 95355    (`gnsInner_add_right`) e hermitiano no argumento (via a forma);
 95356  * ★★★ `gns_isometric_up_tower` — ⟨a⊗1, b⊗1⟩_{N+1} = ⟨a,b⟩_N — os
 95357    degraus da torre são ISOMETRIAS GNS: o pré-Hilbert do fator é UM
 95358    espaço só, andar a andar.
 95359  
 95360  O QUE RESTA (nomeado, sem véu): o quociente pelo núcleo, o
 95361  completamento de Hilbert e o fecho fraco-* da ação — o fator como
 95362  álgebra de von Neumann. O pré-Hilbert isométrico está em kernel.
 95363  
 95364  β jamais literal. Sem sorry, sem axiom.
 95365  -/
 95366  
 95367  namespace TGLExt
 95368  
 95369  open Kronecker Matrix
 95370  open scoped ComplexConjugate
 95371  
 95372  noncomputable section
 95373  
 95374  /-! ## A — a densidade da torre é diagonal positiva -/
 95375  
 95376  /-- os pesos da densidade da torre (a diagonal). -/
 95377  def chainWeights (l : ℝ) : (N : ℕ) → chainIdx N → ℝ
 95378    | 0 => fun i => if i = 0 then l / (1 + l) else 1 / (1 + l)
 95379    | N + 1 => fun p => chainWeights l N p.1
 95380        * (if p.2 = 0 then l / (1 + l) else 1 / (1 + l))
 95381  
 95382  /-- [KERNEL] ★ a densidade É a diagonal dos pesos. -/
 95383  theorem chainDensity_eq_diagonal (l : ℝ) :
 95384      ∀ N : ℕ, chainDensity l N
 95385        = diagonal (fun i => ((chainWeights l N i : ℝ) : ℂ))
 95386    | 0 => by
 95387        rw [show chainDensity l 0 = powersDensity l from rfl]
 95388        unfold powersDensity chainWeights
 95389        congr 1
 95390        funext i
 95391        by_cases hi : i = 0
 95392        · rw [if_pos hi, if_pos hi]
 95393        · rw [if_neg hi, if_neg hi]
 95394    | N + 1 => by
 95395        rw [show chainDensity l (N + 1)
 95396            = chainDensity l N ⊗ₖ powersDensity l from rfl,
 95397          chainDensity_eq_diagonal l N]
 95398        unfold powersDensity
 95399        rw [diagonal_kronecker_diagonal]
 95400        congr 1
 95401        funext p
 95402        rw [show chainWeights l (N + 1) p
 95403            = chainWeights l N p.1
 95404              * (if p.2 = 0 then l / (1 + l) else 1 / (1 + l)) from rfl]
 95405        by_cases hp : p.2 = 0
 95406        · rw [if_pos hp, if_pos hp]
 95407          push_cast
 95408          ring
 95409        · rw [if_neg hp, if_neg hp]
 95410          push_cast
 95411          ring
 95412  
 95413  /-- [KERNEL] ★ os pesos são ≥ 0 em todo andar. -/
 95414  theorem chainWeights_nonneg (l : ℝ) (hl : 0 < l) :
 95415      ∀ (N : ℕ) (i : chainIdx N), 0 ≤ chainWeights l N i
 95416    | 0, i => by
 95417        unfold chainWeights
 95418        by_cases hi : i = 0
 95419        · rw [if_pos hi]
 95420          positivity
 95421        · rw [if_neg hi]
 95422          positivity
 95423    | N + 1, p => by
 95424        unfold chainWeights
 95425        have h1 := chainWeights_nonneg l hl N p.1
 95426        by_cases hp : p.2 = 0
 95427        · rw [if_pos hp]
 95428          have h2 : (0 : ℝ) ≤ l / (1 + l) := by positivity
 95429          exact mul_nonneg h1 h2
 95430        · rw [if_neg hp]
 95431          have h2 : (0 : ℝ) ≤ 1 / (1 + l) := by positivity
 95432          exact mul_nonneg h1 h2
 95433  
 95434  /-! ## B — a positividade sobe a torre -/
 95435  
 95436  /-- [KERNEL] ★★ O ESTADO É POSITIVO EM TODO ANDAR: Re φ_N(a†a) ≥ 0. -/
 95437  theorem chainState_positive (l : ℝ) (hl : 0 < l) (N : ℕ)
 95438      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 95439      0 ≤ (chainState l N (aᴴ * a)).re := by
 95440    unfold chainState
 95441    rw [chainDensity_eq_diagonal l N]
 95442    rw [trace]
 95443    rw [Complex.re_sum]
 95444    apply Finset.sum_nonneg
 95445    intro k _
 95446    rw [diag_apply, diagonal_mul]
 95447    have hdiag : ((aᴴ * a) k k).re = ∑ j, Complex.normSq (a j k) := by
 95448      rw [mul_apply, Complex.re_sum]
 95449      congr 1
 95450      funext j
 95451      rw [conjTranspose_apply,
 95452        show (star (a j k) : ℂ) = conj (a j k) from rfl,
 95453        ← Complex.normSq_eq_conj_mul_self]
 95454      rw [Complex.ofReal_re]
 95455    have him : ((aᴴ * a) k k).im = 0 := by
 95456      rw [mul_apply, Complex.im_sum]
 95457      have hz : ∀ j ∈ Finset.univ, ((aᴴ) k j * a j k).im = 0 := by
 95458        intro j _
 95459        rw [conjTranspose_apply,
 95460          show (star (a j k) : ℂ) = conj (a j k) from rfl,
 95461          ← Complex.normSq_eq_conj_mul_self]
 95462        rw [Complex.ofReal_im]
 95463      rw [Finset.sum_congr rfl hz]
 95464      simp
 95465    rw [Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im, hdiag, him]
 95466    rw [mul_zero, sub_zero]
 95467    apply mul_nonneg (chainWeights_nonneg l hl N k)
 95468    apply Finset.sum_nonneg
 95469    intro j _
 95470    exact Complex.normSq_nonneg _
 95471  
 95472  /-! ## C — o produto GNS e a isometria da torre -/
 95473  
 95474  /-- o produto interno GNS do andar N: ⟨a,b⟩ = φ(a†b). -/
 95475  def gnsInner (l : ℝ) (N : ℕ)
 95476      (a b : Matrix (chainIdx N) (chainIdx N) ℂ) : ℂ :=
 95477    chainState l N (aᴴ * b)
 95478  
 95479  /-- [KERNEL] ★ o produto GNS é aditivo à direita. -/
 95480  theorem gnsInner_add_right (l : ℝ) (N : ℕ)
 95481      (a b c : Matrix (chainIdx N) (chainIdx N) ℂ) :
 95482      gnsInner l N a (b + c) = gnsInner l N a b + gnsInner l N a c := by
 95483    unfold gnsInner chainState
 95484    rw [mul_add, mul_add, trace_add]
 95485  
 95486  /-- [KERNEL] ★ a norma GNS ao quadrado é real ≥ 0 (a forma é positiva). -/
 95487  theorem gnsInner_self_nonneg (l : ℝ) (hl : 0 < l) (N : ℕ)
 95488      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 95489      0 ≤ (gnsInner l N a a).re :=
 95490    chainState_positive l hl N a
 95491  
 95492  /-- [KERNEL] ★★★ A TORRE GNS É ISOMÉTRICA: ⟨a⊗1, b⊗1⟩_{N+1} = ⟨a,b⟩_N —
 95493      os degraus preservam o produto interno GNS; o pré-Hilbert do fator
 95494      é UM espaço só, andar a andar. -/
 95495  theorem gns_isometric_up_tower (l : ℝ) (hl : 0 < l) {N : ℕ}
 95496      (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 95497      gnsInner l (N + 1) (towerStep a) (towerStep b) = gnsInner l N a b := by
 95498    unfold gnsInner
 95499    rw [← towerStep_star, ← towerStep_mul]
 95500    exact chainState_towerStep l hl (aᴴ * b)
 95501  
 95502  end
 95503  
 95504  end TGLExt
 95505  ''',
 95506      "TGLExt/SecondCone.lean":
 95507  r'''import TGLExt.GNSTower
 95508  
 95509  set_option autoImplicit false
 95510  set_option linter.unusedSectionVars false
 95511  set_option linter.unusedVariables false
 95512  set_option maxHeartbeats 1000000
 95513  
 95514  /-!
 95515  # A SEGUNDA DIREÇÃO: cones independentes — e a superposição ENTRE direções
 95516    [TGLExt — v127, o incremento 49 do programa SemifiniteAnalysis]
 95517  
 95518  A v125/v126 fecharam o setor TT de UM cone (x₁−x₀) e seu span. A cara
 95519  que os flags de física pedem é o setor GERAL — e o primeiro degrau real
 95520  é a SEGUNDA direção de propagação:
 95521  
 95522  * `lightCone2` (x₂−x₀) — o segundo cone nulo, com suas ondas e o plano
 95523    de polarizações (1,3) (`epsTT2`: η-traço zero; transversal);
 95524  * ★★ `tt2_ricci_zero` — a onda TT da segunda direção resolve o vácuo
 95525    linearizado (perfil C² qualquer) — a construção NÃO era um acidente
 95526    da direção;
 95527  * ★★ `pd_pd_cross` — a redução MISTA: derivadas do par com cones
 95528    DIFERENTES;
 95529  * ★★★ `tt_cross_direction_ricci_zero` — A SUPERPOSIÇÃO ENTRE DIREÇÕES:
 95530    onda no cone 1 + onda no cone 2 (polarizações e perfis independentes)
 95531    resolve o vácuo linearizado em toda parte — o espaço-solução cruza
 95532    direções de propagação.
 95533  
 95534  HONESTIDADE (nomeada): duas direções ≠ todas; a decomposição completa
 95535  de perturbações gerais e as anomalias seguem ABERTAS; os 5 flags de
 95536  física do gate NÃO se movem.
 95537  
 95538  β jamais literal. Sem sorry, sem axiom.
 95539  -/
 95540  
 95541  namespace TGLExt
 95542  
 95543  noncomputable section
 95544  
 95545  /-! ## A — o segundo cone e suas polarizações -/
 95546  
 95547  /-- o segundo cone: L₂(x) = x₂ − x₀. -/
 95548  def lightCone2 : (Fin 4 → ℝ) →L[ℝ] ℝ :=
 95549    (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 4 => ℝ) (2 : Fin 4))
 95550      - (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 4 => ℝ) (0 : Fin 4))
 95551  
 95552  theorem lightCone2_apply (x : Fin 4 → ℝ) : lightCone2 x = x 2 - x 0 := by
 95553    unfold lightCone2
 95554    simp [ContinuousLinearMap.sub_apply]
 95555  
 95556  /-- a onda da segunda direção. -/
 95557  def lightWave2 (w : ℝ → ℝ) (x : Fin 4 → ℝ) : ℝ := w (lightCone2 x)
 95558  
 95559  /-- a polarização TT da segunda direção: o plano (1,3). -/
 95560  def epsTT2 (a b : ℝ) : Fin 4 → Fin 4 → ℝ := fun μ ν =>
 95561    if μ = 1 ∧ ν = 1 then a
 95562    else if μ = 3 ∧ ν = 3 then -a
 95563    else if (μ = 1 ∧ ν = 3) ∨ (μ = 3 ∧ ν = 1) then b
 95564    else 0
 95565  
 95566  /-- [KERNEL] ★ η-traço ZERO no segundo plano. -/
 95567  theorem epsTT2_traceless (a b : ℝ) :
 95568      (∑ γ : Fin 4, etaDiag γ * epsTT2 a b γ γ) = 0 := by
 95569    unfold etaDiag epsTT2
 95570    rw [Fin.sum_univ_four]
 95571    norm_num [Fin.ext_iff]
 95572  
 95573  /-- [KERNEL] ★ transversal ao segundo cone: linhas 0 e 2 nulas. -/
 95574  theorem epsTT2_transverse (a b : ℝ) (ν : Fin 4) :
 95575      epsTT2 a b 0 ν = 0 ∧ epsTT2 a b 2 ν = 0 := by
 95576    unfold epsTT2
 95577    fin_cases ν <;> norm_num [Fin.ext_iff]
 95578  
 95579  /-! ## B — as reduções da segunda direção e a MISTA -/
 95580  
 95581  theorem pd_scaled_fun2 (c : ℝ) (w w' : ℝ → ℝ)
 95582      (hw : ∀ u, HasDerivAt w (w' u) u) (j : Fin 4) :
 95583      pd j (fun y => c * lightWave2 w y)
 95584        = fun y => c * lightCone2 (Pi.single j 1) * lightWave2 w' y := by
 95585    funext y
 95586    unfold pd
 95587    have hf : HasFDerivAt (fun z => c * lightWave2 w z)
 95588        (c • ((w' (lightCone2 y)) • (lightCone2 : (Fin 4 → ℝ) →L[ℝ] ℝ))) y := by
 95589      have hbase : HasFDerivAt (lightWave2 w)
 95590          ((w' (lightCone2 y)) • (lightCone2 : (Fin 4 → ℝ) →L[ℝ] ℝ)) y :=
 95591        (hw (lightCone2 y)).comp_hasFDerivAt y lightCone2.hasFDerivAt
 95592      exact hbase.const_smul c
 95593    rw [hf.fderiv]
 95594    unfold lightWave2
 95595    simp [smul_eq_mul]
 95596    ring
 95597  
 95598  /-- [KERNEL] ★★ a redução MISTA: o par com cones DIFERENTES. -/
 95599  theorem pd_scaled_fun_cross (c₁ c₂ : ℝ) (w w' v v' : ℝ → ℝ)
 95600      (hw : ∀ u, HasDerivAt w (w' u) u)
 95601      (hv : ∀ u, HasDerivAt v (v' u) u) (j : Fin 4) :
 95602      pd j (fun y => c₁ * lightWave w y + c₂ * lightWave2 v y)
 95603        = fun y => c₁ * lightCone (Pi.single j 1) * lightWave w' y
 95604          + c₂ * lightCone2 (Pi.single j 1) * lightWave2 v' y := by
 95605    funext y
 95606    unfold pd
 95607    have hf : HasFDerivAt
 95608        (fun z => c₁ * lightWave w z + c₂ * lightWave2 v z)
 95609        ((c₁ • ((w' (lightCone y)) • (lightCone : (Fin 4 → ℝ) →L[ℝ] ℝ)))
 95610          + (c₂ • ((v' (lightCone2 y)) • (lightCone2 : (Fin 4 → ℝ) →L[ℝ] ℝ)))) y := by
 95611      have h1 : HasFDerivAt (fun z => c₁ * lightWave w z)
 95612          (c₁ • ((w' (lightCone y)) • (lightCone : (Fin 4 → ℝ) →L[ℝ] ℝ))) y :=
 95613        (((hw (lightCone y)).comp_hasFDerivAt y lightCone.hasFDerivAt).const_smul c₁)
 95614      have h2 : HasFDerivAt (fun z => c₂ * lightWave2 v z)
 95615          (c₂ • ((v' (lightCone2 y)) • (lightCone2 : (Fin 4 → ℝ) →L[ℝ] ℝ))) y :=
 95616        (((hv (lightCone2 y)).comp_hasFDerivAt y lightCone2.hasFDerivAt).const_smul c₂)
 95617      exact h1.add h2
 95618    rw [hf.fderiv]
 95619    unfold lightWave lightWave2
 95620    simp [smul_eq_mul]
 95621    ring
 95622  
 95623  /-- [KERNEL] ★★ a segunda derivada MISTA. -/
 95624  theorem pd_pd_cross (c₁ c₂ : ℝ) (w w' w'' v v' v'' : ℝ → ℝ)
 95625      (hw : ∀ u, HasDerivAt w (w' u) u)
 95626      (hw' : ∀ u, HasDerivAt w' (w'' u) u)
 95627      (hv : ∀ u, HasDerivAt v (v' u) u)
 95628      (hv' : ∀ u, HasDerivAt v' (v'' u) u) (i j : Fin 4) (x : Fin 4 → ℝ) :
 95629      pd i (pd j (fun y => c₁ * lightWave w y + c₂ * lightWave2 v y)) x
 95630        = c₁ * lightCone (Pi.single j 1) * lightCone (Pi.single i 1)
 95631            * w'' (lightCone x)
 95632          + c₂ * lightCone2 (Pi.single j 1) * lightCone2 (Pi.single i 1)
 95633            * v'' (lightCone2 x) := by
 95634    rw [pd_scaled_fun_cross c₁ c₂ w w' v v' hw hv j]
 95635    have h2 := pd_scaled_fun_cross (c₁ * lightCone (Pi.single j 1))
 95636      (c₂ * lightCone2 (Pi.single j 1)) w' w'' v' v'' hw' hv' i
 95637    have h3 := congrFun h2 x
 95638    rw [h3]
 95639    unfold lightWave lightWave2
 95640    ring
 95641  
 95642  theorem lightCone2_single_zero :
 95643      lightCone2 (Pi.single (0 : Fin 4) 1) = -1 := by
 95644    rw [lightCone2_apply]
 95645    simp
 95646  
 95647  theorem lightCone2_single_one :
 95648      lightCone2 (Pi.single (1 : Fin 4) 1) = 0 := by
 95649    rw [lightCone2_apply]
 95650    simp
 95651  
 95652  theorem lightCone2_single_two :
 95653      lightCone2 (Pi.single (2 : Fin 4) 1) = 1 := by
 95654    rw [lightCone2_apply]
 95655    simp
 95656  
 95657  theorem lightCone2_single_three :
 95658      lightCone2 (Pi.single (3 : Fin 4) 1) = 0 := by
 95659    rw [lightCone2_apply]
 95660    simp
 95661  
 95662  /-! ## C — a segunda direção resolve; e a superposição ENTRE direções -/
 95663  
 95664  /-- a onda TT da segunda direção. -/
 95665  def ttWave2 (a b : ℝ) (v : ℝ → ℝ) (μ ν : Fin 4) : (Fin 4 → ℝ) → ℝ :=
 95666    fun x => epsTT2 a b μ ν * lightWave2 v x
 95667  
 95668  /-- [KERNEL] ★★ a onda da SEGUNDA direção resolve o vácuo linearizado. -/
 95669  theorem tt2_ricci_zero (a b : ℝ) (v v' v'' : ℝ → ℝ)
 95670      (hv : ∀ u, HasDerivAt v (v' u) u)
 95671      (hv' : ∀ u, HasDerivAt v' (v'' u) u) (μ ν : Fin 4) (x : Fin 4 → ℝ) :
 95672      linRicci (ttWave2 a b v) μ ν x = 0 := by
 95673    unfold linRicci ttWave2
 95674    have hpp : ∀ (c : ℝ) (i j : Fin 4),
 95675        pd i (pd j (fun y => c * lightWave2 v y)) x
 95676          = c * lightCone2 (Pi.single j 1) * lightCone2 (Pi.single i 1)
 95677            * v'' (lightCone2 x) := by
 95678      intro c i j
 95679      rw [pd_scaled_fun2 c v v' hv j]
 95680      have h2 := pd_scaled_fun2 (c * lightCone2 (Pi.single j 1)) v' v'' hv' i
 95681      have h3 := congrFun h2 x
 95682      rw [h3]
 95683      unfold lightWave2
 95684      ring
 95685    have htr : (fun y => ∑ γ : Fin 4, etaDiag γ *
 95686        (epsTT2 a b γ γ * lightWave2 v y))
 95687        = fun y => (0 : ℝ) * lightWave2 v y := by
 95688      funext y
 95689      rw [Fin.sum_univ_four]
 95690      unfold etaDiag epsTT2
 95691      norm_num [Fin.ext_iff]
 95692    rw [Fin.sum_univ_four]
 95693    rw [hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp]
 95694    rw [htr, hpp 0 μ ν]
 95695    fin_cases μ <;> fin_cases ν <;>
 95696      · norm_num [epsTT2, etaDiag, lightCone2_apply, Pi.single_apply, Fin.ext_iff]
 95697        try ring
 95698  
 95699  /-- o par ENTRE direções: cone 1 (plano 2,3) + cone 2 (plano 1,3). -/
 95700  def ttCross (a b a' b' : ℝ) (w v : ℝ → ℝ) (μ ν : Fin 4) :
 95701      (Fin 4 → ℝ) → ℝ :=
 95702    fun y => epsTT a b μ ν * lightWave w y + epsTT2 a' b' μ ν * lightWave2 v y
 95703  
 95704  /-- [KERNEL] ★★★ A SUPERPOSIÇÃO ENTRE DIREÇÕES: onda no cone 1 + onda no
 95705      cone 2 (polarizações e perfis independentes) resolve o vácuo
 95706      linearizado em toda parte — o espaço-solução CRUZA direções. -/
 95707  theorem tt_cross_direction_ricci_zero (a b a' b' : ℝ)
 95708      (w w' w'' v v' v'' : ℝ → ℝ)
 95709      (hw : ∀ u, HasDerivAt w (w' u) u)
 95710      (hw' : ∀ u, HasDerivAt w' (w'' u) u)
 95711      (hv : ∀ u, HasDerivAt v (v' u) u)
 95712      (hv' : ∀ u, HasDerivAt v' (v'' u) u) (μ ν : Fin 4) (x : Fin 4 → ℝ) :
 95713      linRicci (ttCross a b a' b' w v) μ ν x = 0 := by
 95714    unfold linRicci ttCross
 95715    have hpp : ∀ (c₁ c₂ : ℝ) (i j : Fin 4),
 95716        pd i (pd j (fun y => c₁ * lightWave w y + c₂ * lightWave2 v y)) x
 95717          = c₁ * lightCone (Pi.single j 1) * lightCone (Pi.single i 1)
 95718              * w'' (lightCone x)
 95719            + c₂ * lightCone2 (Pi.single j 1) * lightCone2 (Pi.single i 1)
 95720              * v'' (lightCone2 x) :=
 95721      fun c₁ c₂ i j => pd_pd_cross c₁ c₂ w w' w'' v v' v'' hw hw' hv hv' i j x
 95722    have htr : (fun y => ∑ γ : Fin 4, etaDiag γ *
 95723        (epsTT a b γ γ * lightWave w y + epsTT2 a' b' γ γ * lightWave2 v y))
 95724        = fun y => (0 : ℝ) * lightWave w y + (0 : ℝ) * lightWave2 v y := by
 95725      funext y
 95726      rw [Fin.sum_univ_four]
 95727      unfold etaDiag epsTT epsTT2
 95728      norm_num [Fin.ext_iff]
 95729      ring
 95730    rw [Fin.sum_univ_four]
 95731    rw [hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp, hpp]
 95732    rw [htr, hpp 0 0 μ ν]
 95733    fin_cases μ <;> fin_cases ν <;>
 95734      · norm_num [epsTT, epsTT2, etaDiag, lightCone_apply, lightCone2_apply,
 95735          Pi.single_apply, Fin.ext_iff]
 95736        try ring
 95737  
 95738  end
 95739  
 95740  end TGLExt
 95741  ''',
 95742      "TGLExt/GNSQuotient.lean":
 95743  r'''import TGLExt.SecondCone
 95744  
 95745  set_option autoImplicit false
 95746  set_option linter.unusedSectionVars false
 95747  set_option linter.unusedVariables false
 95748  set_option maxHeartbeats 1000000
 95749  
 95750  /-!
 95751  # O QUOCIENTE GNS: o pré-fator REPRESENTADO — o radical é um ideal à esquerda
 95752    [TGLExt — v128, o incremento 50 do programa SemifiniteAnalysis]
 95753  
 95754  A v127 deu o pré-Hilbert isométrico. O FECHO pede o quociente pelo
 95755  núcleo e a ação que desce. Esta pedra faz o passo ALGÉBRICO exato —
 95756  sem Cauchy–Schwarz, sem completamento:
 95757  
 95758  * `gnsInner_conj_symm` — a forma é HERMITIANA: ⟨a,b⟩ = conj⟨b,a⟩
 95759    (via ρ auto-adjunta e a ciclicidade do traço);
 95760  * `gnsInner_smul_left`/`add_left` — conjugada-linear à esquerda;
 95761  * ★★ `gnsRadical` — o RADICAL N = {a : ∀b, ⟨a,b⟩ = 0} como Submodule ℂ;
 95762  * ★★★ `gnsRadical_left_ideal` — N É UM IDEAL À ESQUERDA: a ∈ N ⟹
 95763    x·a ∈ N (⟨x a, b⟩ = ⟨a, x† b⟩ = 0) — a condição EXATA para a álgebra
 95764    agir no quociente;
 95765  * ★★★ `gnsInner_wd_left`/`gnsInner_wd_right` — o produto interno DESCE
 95766    ao quociente M/N (independe do representante nas duas faces);
 95767  * ★★★ `leftAction_wd` — a ação esquerda x·[a] = [x·a] DESCE ao
 95768    quociente (bem-definida pelo ideal) — O PRÉ-FATOR REPRESENTADO.
 95769  
 95770  O QUE RESTA (nomeado, sem véu): o completamento de Hilbert de M/N e o
 95771  fecho fraco-* da álgebra representada — o fator de von Neumann como
 95772  objeto topológico. A representação algébrica (GNS finito) está fechada;
 95773  o completamento é o programa.
 95774  
 95775  β jamais literal. Sem sorry, sem axiom.
 95776  -/
 95777  
 95778  namespace TGLExt
 95779  
 95780  open Kronecker Matrix
 95781  open scoped ComplexConjugate
 95782  
 95783  noncomputable section
 95784  
 95785  variable {l : ℝ} {N : ℕ}
 95786  
 95787  /-! ## A — a forma é hermitiana e conjugada-linear -/
 95788  
 95789  /-- [KERNEL] a densidade da torre é auto-adjunta (diagonal real). -/
 95790  theorem chainDensity_selfadjoint (l : ℝ) (N : ℕ) :
 95791      (chainDensity l N)ᴴ = chainDensity l N := by
 95792    rw [chainDensity_eq_diagonal l N]
 95793    rw [diagonal_conjTranspose]
 95794    congr 1
 95795    funext i
 95796    rw [Pi.star_apply, Complex.star_def, Complex.conj_ofReal]
 95797  
 95798  /-- [KERNEL] ★ A FORMA É HERMITIANA: ⟨a,b⟩ = conj⟨b,a⟩. -/
 95799  theorem gnsInner_conj_symm (l : ℝ) (N : ℕ)
 95800      (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 95801      gnsInner l N a b = conj (gnsInner l N b a) := by
 95802    unfold gnsInner chainState
 95803    rw [show conj ((chainDensity l N * (bᴴ * a)).trace)
 95804        = star ((chainDensity l N * (bᴴ * a)).trace) from rfl]
 95805    rw [← trace_conjTranspose]
 95806    rw [conjTranspose_mul, conjTranspose_mul, conjTranspose_conjTranspose,
 95807      chainDensity_selfadjoint]
 95808    exact trace_mul_comm (chainDensity l N) (aᴴ * b)
 95809  
 95810  /-- [KERNEL] ★ conjugada-linear à esquerda (soma). -/
 95811  theorem gnsInner_add_left (l : ℝ) (N : ℕ)
 95812      (a b c : Matrix (chainIdx N) (chainIdx N) ℂ) :
 95813      gnsInner l N (a + b) c = gnsInner l N a c + gnsInner l N b c := by
 95814    unfold gnsInner chainState
 95815    rw [conjTranspose_add, add_mul, mul_add, trace_add]
 95816  
 95817  /-- [KERNEL] ★ conjugada-linear à esquerda (escalar). -/
 95818  theorem gnsInner_smul_left (l : ℝ) (N : ℕ) (c : ℂ)
 95819      (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 95820      gnsInner l N (c • a) b = conj c * gnsInner l N a b := by
 95821    unfold gnsInner chainState
 95822    rw [conjTranspose_smul, smul_mul_assoc, mul_smul_comm, trace_smul]
 95823    rw [Complex.star_def, smul_eq_mul]
 95824  
 95825  /-! ## B — o radical como ideal à esquerda -/
 95826  
 95827  /-- ★★ O RADICAL GNS: N = {a : ∀ b, ⟨a,b⟩ = 0} — o núcleo à esquerda
 95828      da forma, como submódulo ℂ. -/
 95829  def gnsRadical (l : ℝ) (N : ℕ) :
 95830      Submodule ℂ (Matrix (chainIdx N) (chainIdx N) ℂ) where
 95831    carrier := {a | ∀ b, gnsInner l N a b = 0}
 95832    zero_mem' := by
 95833      intro b
 95834      unfold gnsInner chainState
 95835      rw [conjTranspose_zero, zero_mul, mul_zero, trace_zero]
 95836    add_mem' := by
 95837      intro a b ha hb c
 95838      rw [gnsInner_add_left, ha c, hb c, add_zero]
 95839    smul_mem' := by
 95840      intro c a ha b
 95841      rw [gnsInner_smul_left, ha b, mul_zero]
 95842  
 95843  theorem mem_gnsRadical (l : ℝ) (N : ℕ)
 95844      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 95845      a ∈ gnsRadical l N ↔ ∀ b, gnsInner l N a b = 0 := Iff.rfl
 95846  
 95847  /-- [KERNEL] ★ a chave: ⟨x·a, b⟩ = ⟨a, x†·b⟩. -/
 95848  theorem gnsInner_mul_left_adjoint (l : ℝ) (N : ℕ)
 95849      (x a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 95850      gnsInner l N (x * a) b = gnsInner l N a (xᴴ * b) := by
 95851    unfold gnsInner chainState
 95852    rw [conjTranspose_mul, mul_assoc, ← mul_assoc aᴴ]
 95853  
 95854  /-- [KERNEL] ★★★ O RADICAL É UM IDEAL À ESQUERDA: a ∈ N ⟹ x·a ∈ N —
 95855      a condição EXATA para a álgebra agir no quociente. -/
 95856  theorem gnsRadical_left_ideal (l : ℝ) (N : ℕ)
 95857      {a : Matrix (chainIdx N) (chainIdx N) ℂ} (ha : a ∈ gnsRadical l N)
 95858      (x : Matrix (chainIdx N) (chainIdx N) ℂ) :
 95859      x * a ∈ gnsRadical l N := by
 95860    intro b
 95861    rw [gnsInner_mul_left_adjoint]
 95862    exact ha (xᴴ * b)
 95863  
 95864  /-! ## C — o produto interno e a ação DESCEM ao quociente -/
 95865  
 95866  /-- [KERNEL] ★★★ o produto interno DESCE (face esquerda): se a − a' ∈ N
 95867      então ⟨a,b⟩ = ⟨a',b⟩. -/
 95868  theorem gnsInner_wd_left (l : ℝ) (N : ℕ)
 95869      {a a' : Matrix (chainIdx N) (chainIdx N) ℂ}
 95870      (h : a - a' ∈ gnsRadical l N) (b : Matrix (chainIdx N) (chainIdx N) ℂ) :
 95871      gnsInner l N a b = gnsInner l N a' b := by
 95872    have hz : gnsInner l N (a - a') b = 0 := h b
 95873    rw [sub_eq_add_neg, gnsInner_add_left] at hz
 95874    have hneg : gnsInner l N (-a') b = - gnsInner l N a' b := by
 95875      rw [show (-a') = (-1 : ℂ) • a' by rw [neg_one_smul], gnsInner_smul_left]
 95876      simp
 95877    rw [hneg] at hz
 95878    linear_combination (norm := module) hz
 95879  
 95880  /-- [KERNEL] ★★★ o produto interno DESCE (face direita): usa a
````
