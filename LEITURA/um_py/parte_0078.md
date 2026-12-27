<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 78 de 484 · reading edition, part 78 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 103.448 a 104.944 do um.py; bytes [6190573, 6260012) da fonte (o original exato desta faixa: `curl -L -r 6190573-6260011 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0077.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0079.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0078.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
103448  /-- [KERNEL] ★★★ (⟹) O CONVERSO DO OPERADOR, por X = 1: se a compressão
103449      comuta com Ad(u) em TODO x, então Ad(u) fixa p. -/
103450  theorem fixed_of_compression_covariance {p u v : R} (huv : u * v = 1)
103451      (hp : p * p = p)
103452      (hcov : ∀ x : R, compressOp p (u * x * v) = u * compressOp p x * v) :
103453      u * p * v = p := by
103454    have h := (hcov 1).symm
103455    simpa only [compressOp, mul_one, huv, hp] using h
103456  
103457  /-- [KERNEL] ★★★ A PARTIÇÃO DO JUÍZO: se a conjugação leva a face na
103458      face oposta (f p = 1 − p, f 1 = 1), então A_C + f(A_C) = −1 —
103459      as duas faces do Amor cobrem o todo. -/
103460  theorem love_partition {p : R} (f : R →+ R) (hf1 : f 1 = 1)
103461      (hfp : f p = 1 - p) : (-(1 - p)) + f (-(1 - p)) = -1 := by
103462    rw [map_neg, map_sub, hf1, hfp]
103463    abel
103464  
103465  end RingFace
103466  
103467  section StarFace
103468  
103469  variable {R : Type*} [Ring R] [StarRing R]
103470  
103471  /-- [KERNEL] ★★ UNITARIEDADE FRACTAL: u unitário (star u · u = 1 =
103472      u · star u) fixando p (com p projeção) ⟹ o canto p·u·p é unitário
103473      NO canto: (p·u·p)† · (p·u·p) = p = 1_P. -/
103474  theorem corner_unitarity {p u : R} (hp : p * p = p) (hsp : star p = p)
103475      (h1 : star u * u = 1) (h2 : u * star u = 1)
103476      (hfix : u * p * star u = p) :
103477      star (p * u * p) * (p * u * p) = p := by
103478    have hcomm : p * u = u * p := comm_of_fixed h1 hfix
103479    have hcomm' : p * star u = star u * p := comm_of_fixed' h1 hfix
103480    have hstar : star (p * u * p) = p * star u * p := by
103481      rw [star_mul, star_mul, hsp]
103482      simp only [mul_assoc]
103483    rw [hstar]
103484    calc p * star u * p * (p * u * p)
103485        = p * star u * (p * p) * u * p := by simp only [mul_assoc]
103486      _ = p * star u * p * u * p := by rw [hp]
103487      _ = star u * p * p * u * p := by rw [hcomm']
103488      _ = star u * p * u * p := by rw [mul_assoc (star u) p p, hp]
103489      _ = star u * (p * u) * p := by simp only [mul_assoc]
103490      _ = star u * (u * p) * p := by rw [hcomm]
103491      _ = star u * u * (p * p) := by simp only [mul_assoc]
103492      _ = 1 * p := by rw [h1, hp]
103493      _ = p := one_mul p
103494  
103495  end StarFace
103496  
103497  end
103498  
103499  end TGLExt
103500  ''',
103501      "TGLExt/FractalUnitarity.lean":
103502  r'''import TGLExt.TheNameOperator
103503  
103504  set_option autoImplicit false
103505  set_option linter.unusedSectionVars false
103506  set_option maxHeartbeats 1000000
103507  
103508  /-!
103509  # A UNITARIEDADE FRACTAL: o Um reaparece como unidade de cada escala
103510    [TGLExt — v162, RASCUNHO da pedra 116; casa "Nós" (17/08/2026)]
103511  
103512  Do primeiro JSON da tipagem canônica (17/08): *"a unitariedade não é
103513  solitária, é fractal"* — a ação unitária preserva a condição de
103514  identidade de TODO canto, e a árvore de distinções atravessa inteira:
103515  
103516  * ★★★ `ad_preserves_projection` — Ad(u) leva projeção em projeção:
103517    a lei de identidade local sobrevive ao transporte;
103518  * ★★★ `ad_preserves_star_projection` — e preserva a auto-adjunção:
103519    o transporte não quebra a realidade da face;
103520  * ★★ `ad_preserves_orthogonality` — faces ortogonais seguem ortogonais:
103521    a DISTINÇÃO atravessa (P₀ ⊥ P₁ ⟹ uP₀u† ⊥ uP₁u†);
103522  * ★★★ `ad_preserves_splitting` — a refinação atravessa: P = P₀ + P₁
103523    ⟹ uPu† = uP₀u† + uP₁u† — A ÁRVORE INTEIRA é transportada;
103524  * ★★ `subcorner_unit` — a recursão da identidade: q ≤ p (q = qp = pq)
103525    ⟹ q é a unidade do seu subcanto DENTRO do canto de p:
103526    1 ⊃ 1_P ⊃ 1_Q ⊃ ⋯ sem que nenhum se confunda com o outro.
103527  
103528  "O Um não se perde quando se distingue. O Um reaparece como unidade de
103529  cada escala na qual sua identidade é preservada."
103530  
103531  Honestidades: álgebra finitária de anel/estrela; a leitura fractal é
103532  [ONTO] sobre estes teoremas exatos; nada sobre III₁; β jamais literal;
103533  o gate NÃO se move. Sem sorry, sem axiom.
103534  -/
103535  
103536  namespace TGLExt
103537  
103538  noncomputable section
103539  
103540  section Fractal
103541  
103542  variable {R : Type*} [Ring R]
103543  
103544  /-- [KERNEL] ★★★ Ad(u) LEVA PROJEÇÃO EM PROJEÇÃO: com v inverso de u,
103545      (u·p·v)² = u·p·v — a lei de identidade local sobrevive. -/
103546  theorem ad_preserves_projection {p u v : R} (hvu : v * u = 1)
103547      (hp : p * p = p) : (u * p * v) * (u * p * v) = u * p * v := by
103548    calc (u * p * v) * (u * p * v) = u * p * (v * u) * p * v := by
103549          simp only [mul_assoc]
103550      _ = u * p * p * v := by rw [hvu, mul_one]
103551      _ = u * p * v := by rw [mul_assoc u p p, hp]
103552  
103553  /-- [KERNEL] ★★ FACES ORTOGONAIS SEGUEM ORTOGONAIS: a distinção
103554      atravessa o transporte. -/
103555  theorem ad_preserves_orthogonality {p q u v : R} (hvu : v * u = 1)
103556      (hpq : p * q = 0) : (u * p * v) * (u * q * v) = 0 := by
103557    calc (u * p * v) * (u * q * v) = u * p * (v * u) * q * v := by
103558          simp only [mul_assoc]
103559      _ = u * p * q * v := by rw [hvu, mul_one]
103560      _ = u * 0 * v := by rw [mul_assoc u p q, hpq, mul_zero]
103561      _ = 0 := by rw [mul_zero, zero_mul]
103562  
103563  /-- [KERNEL] ★★★ A REFINAÇÃO ATRAVESSA: P = P₀ + P₁ ⟹ o transporte
103564      respeita a soma — a árvore de distinções viaja INTEIRA. -/
103565  theorem ad_preserves_splitting {p p0 p1 u v : R}
103566      (hsplit : p = p0 + p1) :
103567      u * p * v = u * p0 * v + u * p1 * v := by
103568    rw [hsplit, mul_add, add_mul]
103569  
103570  /-- [KERNEL] ★★★ e a auto-adjunção sobrevive (com u unitário):
103571      star(u·p·u†) = u·p·u† quando star p = p. -/
103572  theorem ad_preserves_star_projection {R : Type*} [Ring R] [StarRing R]
103573      {p u : R} (hsp : star p = p) :
103574      star (u * p * star u) = u * p * star u := by
103575    rw [star_mul, star_mul, star_star, hsp, mul_assoc]
103576  
103577  /-- [KERNEL] ★★ A RECURSÃO DA IDENTIDADE: se q vive dentro de p
103578      (q·p = q e p·q = q), então q é idempotente-relativo — a unidade
103579      do subcanto dentro do canto: 1 ⊃ 1_P ⊃ 1_Q ⊃ ⋯. -/
103580  theorem subcorner_unit {p q : R} (hq : q * q = q) (hqp : q * p = q)
103581      (hpq : p * q = q) (x : R) :
103582      q * (p * x * p) * q = q * x * q := by
103583    calc q * (p * x * p) * q = (q * p) * x * (p * q) := by
103584          simp only [mul_assoc]
103585      _ = q * x * q := by rw [hqp, hpq]
103586  
103587  end Fractal
103588  
103589  end
103590  
103591  end TGLExt
103592  ''',
103593      "TGLExt/EquivariantSection.lean":
103594  r'''import TGLExt.Ergodicity
103595  
103596  set_option autoImplicit false
103597  set_option linter.unusedSectionVars false
103598  set_option maxHeartbeats 800000
103599  
103600  /-!
103601  # A SEÇÃO ERGÓDICA EQUIVARIANTE — face finita
103602    [TGLExt — a condicional «seção ergódica equivariante» do pacote
103603     TGL_SOLDERED_BREUER_HILBERT_PACKAGE ganha a sua face finita]
103604  
103605  O v56 nomeou o único aberto (o pacote soldado de Breuer–Hilbert) com
103606  três condicionais; uma delas é a SEÇÃO ERGÓDICA EQUIVARIANTE. A sombra
103607  130_ a construiu numericamente sobre a rede de Powers (a seção espectral
103608  comuta com o shift da rede); esta pedra prova a FACE FINITA em kernel:
103609  
103610  * `specExpect` — a seção espectral GERAL (pesos DEGENERADOS permitidos:
103611    é onde a equivariância vive — a rede homogênea tem pesos repetidos que
103612    o shift permuta). No caso injetivo colapsa em `diagExpect`
103613    (`specExpect_of_injective`).
103614  * `specExpect_one`, `specExpect_idem` — é esperança (unital, idempotente);
103615  * `rhoD_commute_specExpect` — cai no CENTRALIZADOR de ρ_D;
103616  * `sigma_fixed_specExpect` — é FIXA pelo fluxo modular;
103617  * `trace_rhoD_specExpect` — preserva o estado (a seção não gasta);
103618  * ★ `sigma_fixed_iff_specExpect` — O SETOR FIXO É A SEÇÃO, MESMO
103619    DEGENERADO: `(∀ t, σₜ(x) = x) ↔ x = specExpect d x` — generaliza
103620    estritamente o `sigma_fixed_iff_diag` (que exigia d injetivo);
103621  * ★ `specExpect_equivariant` — A EQUIVARIÂNCIA: toda simetria
103622    `e : Equiv.Perm n` que preserva o peso (`d ∘ e = d`) comuta com a
103623    seção: `E(x ∘ e) = E(x) ∘ e` (em forma de `submatrix`) — a seção que
103624    nasce do fluxo respeita TODA simetria do estado. O que a sombra 130_
103625    mediu vira TEOREMA.
103626  
103627  HONESTIDADE: face FINITA. O contínuo (Davies/N3), a subordinação
103628  Poisson–Cauchy e o III₁ genuíno seguem onde estão — a condicional do
103629  pacote NÃO fecha aqui; ganha o primeiro degrau em kernel. β JAMAIS
103630  entra no Lean. Sem sorry, sem axiom. Negativo honesto é resultado.
103631  -/
103632  
103633  namespace TGLExt
103634  
103635  open Matrix
103636  
103637  noncomputable section
103638  
103639  variable {n : Type} [Fintype n] [DecidableEq n]
103640  
103641  open scoped Classical in
103642  /-- A SEÇÃO ESPECTRAL GERAL: mantém as entradas de peso igual
103643      (`d i = d j`), zera as demais. Com pesos degenerados mantém BLOCOS —
103644      o caso da rede homogênea, onde a equivariância vive. -/
103645  def specExpect (d : n → ℝ) (x : Matrix n n ℂ) : Matrix n n ℂ :=
103646    of fun i j => if d i = d j then x i j else 0
103647  
103648  open scoped Classical in
103649  @[simp] theorem specExpect_apply (d : n → ℝ) (x : Matrix n n ℂ) (i j : n) :
103650      specExpect d x i j = if d i = d j then x i j else 0 := rfl
103651  
103652  /-- No caso NÃO-degenerado a seção espectral é a esperança diagonal:
103653      `specExpect` estende `diagExpect`, não o substitui. -/
103654  theorem specExpect_of_injective (d : n → ℝ) (hinj : Function.Injective d)
103655      (x : Matrix n n ℂ) : specExpect d x = diagExpect x := by
103656    ext i j
103657    by_cases hij : i = j
103658    · subst hij
103659      simp [diagExpect, diag]
103660    · have hd : d i ≠ d j := fun hc => hij (hinj hc)
103661      simp [hd, diagExpect, hij]
103662  
103663  /-- A seção é UNITAL: `E(1) = 1` — a esperança não inventa nem perde o Um. -/
103664  theorem specExpect_one (d : n → ℝ) : specExpect d (1 : Matrix n n ℂ) = 1 := by
103665    ext i j
103666    by_cases hij : i = j
103667    · subst hij; simp
103668    · simp [Matrix.one_apply_ne hij, ite_self]
103669  
103670  /-- A seção é IDEMPOTENTE: `E(E(x)) = E(x)` — guardar duas vezes é guardar. -/
103671  theorem specExpect_idem (d : n → ℝ) (x : Matrix n n ℂ) :
103672      specExpect d (specExpect d x) = specExpect d x := by
103673    ext i j
103674    by_cases h : d i = d j
103675    · simp [h]
103676    · simp [h]
103677  
103678  /-- A seção cai no CENTRALIZADOR do estado: `[ρ_D, E(x)] = 0` — o setor
103679      onde o traço emerge (G2) recebe a seção. -/
103680  theorem rhoD_commute_specExpect (d : n → ℝ) (x : Matrix n n ℂ) :
103681      rhoD d * specExpect d x = specExpect d x * rhoD d := by
103682    ext i j
103683    by_cases h : d i = d j
103684    · simp [rhoD, diagonal_mul, mul_diagonal, h, mul_comm]
103685    · simp [rhoD, diagonal_mul, mul_diagonal, h]
103686  
103687  /-- A seção é FIXA pelo fluxo modular: `σₜ(E(x)) = E(x)` — nas entradas
103688      mantidas os pesos coincidem e a fase modular vale 1. -/
103689  theorem sigma_fixed_specExpect (d : n → ℝ) (hd : ∀ i, 0 < d i)
103690      (x : Matrix n n ℂ) (t : ℝ) :
103691      sigma (rhoD d) t (specExpect d x) = specExpect d x := by
103692    ext i j
103693    rw [sigma_diagonal_apply d hd t]
103694    by_cases h : d i = d j
103695    · simp [h]
103696    · simp [h]
103697  
103698  /-- A seção PRESERVA O ESTADO: `Tr(ρ_D E(x)) = Tr(ρ_D x)` — guardar não
103699      gasta (a diagonal é mantida inteira). -/
103700  theorem trace_rhoD_specExpect (d : n → ℝ) (x : Matrix n n ℂ) :
103701      (rhoD d * specExpect d x).trace = (rhoD d * x).trace := by
103702    simp only [Matrix.trace, Matrix.diag, rhoD, diagonal_mul]
103703    exact Finset.sum_congr rfl fun i _ => by simp
103704  
103705  /-- ★ O SETOR FIXO É A SEÇÃO — MESMO DEGENERADO: `(∀ t, σₜ(x) = x) ↔
103706      x = specExpect d x`. Generaliza `sigma_fixed_iff_diag` (que pedia
103707      `d` injetivo): a obstrução nunca foi o ÍNDICE repetido, é o PESO
103708      distinto — em `t★ = π/(log dᵢ − log dⱼ)` a fase vira −1 e a entrada
103709      morre. -/
103710  theorem sigma_fixed_iff_specExpect (d : n → ℝ) (hd : ∀ i, 0 < d i)
103711      (x : Matrix n n ℂ) :
103712      (∀ t, sigma (rhoD d) t x = x) ↔ x = specExpect d x := by
103713    constructor
103714    · intro h
103715      ext i j
103716      by_cases hdij : d i = d j
103717      · simp [hdij]
103718      · have hlog : Real.log (d i) ≠ Real.log (d j) := fun hc =>
103719          hdij (Real.log_injOn_pos (Set.mem_Ioi.mpr (hd i))
103720            (Set.mem_Ioi.mpr (hd j)) hc)
103721        have hr : Real.log (d i) - Real.log (d j) ≠ 0 := sub_ne_zero.mpr hlog
103722        have hkey : Complex.exp (((Real.pi / (Real.log (d i) - Real.log (d j)) : ℝ) : ℂ)
103723            * Complex.I * ((Real.log (d i) : ℂ) - (Real.log (d j) : ℂ))) * x i j
103724            = x i j := by
103725          rw [← sigma_diagonal_apply d hd (Real.pi / (Real.log (d i) - Real.log (d j))) x i j]
103726          exact Matrix.ext_iff.mpr (h _) i j
103727        have harg : ((Real.pi / (Real.log (d i) - Real.log (d j)) : ℝ) : ℂ)
103728            * Complex.I * ((Real.log (d i) : ℂ) - (Real.log (d j) : ℂ))
103729            = (Real.pi : ℂ) * Complex.I := by
103730          rw [mul_right_comm, ← Complex.ofReal_sub, ← Complex.ofReal_mul,
103731            div_mul_cancel₀ _ hr]
103732        rw [harg, Complex.exp_pi_mul_I, neg_one_mul] at hkey
103733        have hx0 : x i j = 0 := add_self_eq_zero.mp (neg_eq_iff_add_eq_zero.mp hkey)
103734        simp [hdij, hx0]
103735    · intro hx t
103736      rw [hx]
103737      exact sigma_fixed_specExpect d hd x t
103738  
103739  /-- ★★ A EQUIVARIÂNCIA — o teorema da pedra: toda simetria da rede que
103740      preserva o peso comuta com a seção. Para `e : Equiv.Perm n` com
103741      `d ∘ e = d`: `E(x ∘ (e,e)) = E(x) ∘ (e,e)` (conjugação pela
103742      permutação, em forma de `submatrix`). A seção ergódica que nasce do
103743      fluxo respeita TODA simetria do estado — a condicional do pacote,
103744      face finita, agora TEOREMA. -/
103745  theorem specExpect_equivariant (d : n → ℝ) (e : Equiv.Perm n)
103746      (hde : ∀ i, d (e i) = d i) (x : Matrix n n ℂ) :
103747      specExpect d (x.submatrix e e) = (specExpect d x).submatrix e e := by
103748    ext i j
103749    by_cases h : d i = d j
103750    · simp [Matrix.submatrix_apply, hde, h]
103751    · simp [Matrix.submatrix_apply, hde, h]
103752  
103753  end
103754  
103755  end TGLExt
103756  ''',
103757      "TGLExt/SolderSignature.lean":
103758  r'''import TGLExt.SolderField
103759  
103760  set_option autoImplicit false
103761  set_option linter.unusedSectionVars false
103762  set_option maxHeartbeats 800000
103763  
103764  /-!
103765  # A ASSINATURA PLENA DA SOLDA: (1,3) em todo ponto
103766    [TGLExt — item A da ordem de fechamento: a condicional «solda»]
103767  
103768  O v63 provou `det g = −(det e)²` e NOMEOU o resto: «a assinatura plena
103769  de Sylvester é [KNOWN clássico, kernel OPEN]». O v107 construiu o campo
103770  `theSolderField x = diag((1+x₀²)², −1, −1, −1)`. Esta pedra FECHA a
103771  assinatura plena PARA O CAMPO CONSTRUÍDO — sem teoria de inércia
103772  externa: a solda é diagonal explícita, e a inércia sai entrada a
103773  entrada, em TODO ponto do espaço-tempo:
103774  
103775  * ★ `theSolderField_inertia` — o DADO DE INÉRCIA completo, como iff:
103776    a entrada `i` é positiva ⟺ `i = 0`; negativa ⟺ `i ≠ 0` — exatamente
103777    UMA direção temporal e TRÊS espaciais, em todo `x`;
103778  * `theSolderField_offdiag` — fora da diagonal é zero (a base do frame
103779    curvo já diagonaliza a solda: autovalores = entradas);
103780  * ★ `theSolderField_timelike_basis` / `theSolderField_spacelike_basis`
103781    — a forma quadrática nos eixos: `Q(e₀) > 0` e `Q(eᵢ) < 0` (i ≠ 0) —
103782    o cone de luz tem interior e exterior em todo ponto;
103783  * `theSolderField_signature_sum` — a soma dos sinais é `1 − 3 = −2`
103784    (a marca numérica da assinatura lorentziana 4D).
103785  
103786  HONESTIDADE: fecha a assinatura PARA O HABITANTE (o campo do v107,
103787  diagonal por construção); a lei de inércia de Sylvester GERAL (base
103788  arbitrária) segue [KNOWN clássico] — nomeada, não usada: aqui nada a
103789  requer, porque a diagonalização é explícita. β JAMAIS entra no Lean.
103790  Sem sorry, sem axiom. Negativo honesto é resultado.
103791  -/
103792  
103793  namespace TGLExt
103794  
103795  open Matrix
103796  
103797  noncomputable section
103798  
103799  /-- Abreviação local: a entrada diagonal da solda no ponto `x`. -/
103800  private theorem solder_diag_entry (x : Fin 4 → ℝ) (i : Fin 4) :
103801      theSolderField x i i = if i = 0 then profileFn x ^ 2 else -1 := by
103802    rw [theSolderField_eq]
103803    exact Matrix.diagonal_apply_eq _ i
103804  
103805  /-- ★ O DADO DE INÉRCIA COMPLETO, em todo ponto: positiva ⟺ temporal
103806      (`i = 0`); negativa ⟺ espacial (`i ≠ 0`). Uma direção de tempo,
103807      três de espaço — a assinatura (1,3), entrada a entrada. -/
103808  theorem theSolderField_inertia (x : Fin 4 → ℝ) (i : Fin 4) :
103809      (0 < theSolderField x i i ↔ i = 0)
103810        ∧ (theSolderField x i i < 0 ↔ i ≠ 0) := by
103811    rw [solder_diag_entry]
103812    by_cases hi : i = 0
103813    · rw [if_pos hi]
103814      exact ⟨iff_of_true (pow_pos (profileFn_pos x) 2) hi,
103815             iff_of_false (not_lt.mpr (pow_pos (profileFn_pos x) 2).le)
103816               (fun h => h hi)⟩
103817    · rw [if_neg hi]
103818      exact ⟨iff_of_false (by norm_num) hi,
103819             iff_of_true (by norm_num) hi⟩
103820  
103821  /-- Fora da diagonal a solda é ZERO em todo ponto: a base do frame curvo
103822      já a diagonaliza — os autovalores são as entradas. -/
103823  theorem theSolderField_offdiag (x : Fin 4 → ℝ) (i j : Fin 4) (hij : i ≠ j) :
103824      theSolderField x i j = 0 := by
103825    rw [theSolderField_eq]
103826    exact Matrix.diagonal_apply_ne _ hij
103827  
103828  /-- ★ O EIXO TEMPORAL: `Q(e₀) = g₀₀ > 0` em todo ponto — o interior do
103829      cone de luz existe em toda parte. -/
103830  theorem theSolderField_timelike_basis (x : Fin 4 → ℝ) :
103831      0 < theSolderField x 0 0 :=
103832    ((theSolderField_inertia x 0).1).mpr rfl
103833  
103834  /-- ★ OS EIXOS ESPACIAIS: `Q(eᵢ) = gᵢᵢ < 0` para `i ≠ 0` — o exterior
103835      do cone existe em toda parte. -/
103836  theorem theSolderField_spacelike_basis (x : Fin 4 → ℝ) (i : Fin 4)
103837      (hi : i ≠ 0) : theSolderField x i i < 0 :=
103838    ((theSolderField_inertia x i).2).mpr hi
103839  
103840  /-- A MARCA NUMÉRICA da assinatura: a soma dos sinais das entradas
103841      diagonais é `1 − 3 = −2` em todo ponto (uma temporal, três
103842      espaciais). -/
103843  theorem theSolderField_signature_sum (x : Fin 4 → ℝ) :
103844      (∑ i : Fin 4, Real.sign (theSolderField x i i)) = -2 := by
103845    have h0 : Real.sign (theSolderField x 0 0) = 1 :=
103846      Real.sign_of_pos (theSolderField_timelike_basis x)
103847    have hs : ∀ i : Fin 4, i ≠ 0 → Real.sign (theSolderField x i i) = -1 :=
103848      fun i hi => Real.sign_of_neg (theSolderField_spacelike_basis x i hi)
103849    rw [Fin.sum_univ_four]
103850    rw [h0, hs 1 (by decide), hs 2 (by decide), hs 3 (by decide)]
103851    norm_num
103852  
103853  end
103854  
103855  end TGLExt
103856  ''',
103857      "TGLExt/ErgodicMeanSection.lean":
103858  r'''import TGLExt.EquivariantSection
103859  import Mathlib.Analysis.SpecificLimits.Basic
103860  
103861  set_option autoImplicit false
103862  set_option linter.unusedSectionVars false
103863  set_option maxHeartbeats 1600000
103864  
103865  /-!
103866  # O LIMITE ERGÓDICO: a média de Birkhoff CONVERGE para a seção
103867    [TGLExt — item A da ordem de fechamento: a condicional «seção
103868     ergódica» ganha o seu conteúdo ERGÓDICO em kernel]
103869  
103870  O v166 (`EquivariantSection`) provou a ÁLGEBRA da seção (esperança,
103871  centralizador, fixidez, equivariância). Faltava o que faz dela
103872  ERGÓDICA: o LIMITE. Esta pedra o prova — a média de Birkhoff do fluxo
103873  modular converge, entrada a entrada, para `specExpect`:
103874  
103875  * ★★ `birkhoff_tendsto_specExpect` — para um passo RESOLVENTE `s`
103876    (que «vê» cada par de pesos distintos: `e^{isΔ} ≠ 1`), a média
103877    `(1/N) ∑_{k<N} σ_{ks}(x)` TENDE a `specExpect d x` quando `N → ∞`.
103878    Rota: cada entrada é geométrica (`σ_{ks}(x)ᵢⱼ = zᵏ xᵢⱼ` com
103879    `z = e^{isΔᵢⱼ}`, `|z| = 1`); pares iguais dão média constante;
103880    pares distintos somam `(z^N−1)/(z−1)`, com norma `≤ 2/‖z−1‖`,
103881    esmagada por `1/N` — o cancelamento de fase É a ergodicidade;
103882  * ★ `birkhoff_limit_equivariant` — o LIMITE herda a equivariância da
103883    seção (com o v166): a média ergódica de uma simetria do estado é a
103884    simetria da média — a SEÇÃO ERGÓDICA EQUIVARIANTE, com limite e
103885    tudo, em kernel.
103886  
103887  HONESTIDADE: face finita, passo resolvente como hipótese NOMEADA (o
103888  genérico a satisfaz; o contínuo de Davies/N3 e a subordinação
103889  Poisson–Cauchy seguem onde estão). β JAMAIS entra no Lean. Sem sorry,
103890  sem axiom. Negativo honesto é resultado.
103891  -/
103892  
103893  namespace TGLExt
103894  
103895  open Matrix Filter
103896  
103897  noncomputable section
103898  
103899  variable {n : Type} [Fintype n] [DecidableEq n]
103900  
103901  /-- A fase elementar do par `(i,j)` sob o passo `s`:
103902      `z = e^{i·s·(log dᵢ − log dⱼ)}`. -/
103903  def stepPhase (d : n → ℝ) (s : ℝ) (i j : n) : ℂ :=
103904    Complex.exp ((s : ℂ) * Complex.I
103905      * ((Real.log (d i) : ℂ) - (Real.log (d j) : ℂ)))
103906  
103907  /-- A fase elementar tem MÓDULO 1: o fluxo não pesa, só gira. -/
103908  theorem stepPhase_abs (d : n → ℝ) (s : ℝ) (i j : n) :
103909      ‖stepPhase d s i j‖ = 1 := by
103910    unfold stepPhase
103911    rw [Complex.norm_exp]
103912    have hre : ((s : ℂ) * Complex.I
103913        * ((Real.log (d i) : ℂ) - (Real.log (d j) : ℂ))).re = 0 := by
103914      simp [Complex.mul_re, Complex.mul_im]
103915    rw [hre, Real.exp_zero]
103916  
103917  /-- A entrada da órbita é GEOMÉTRICA: `σ_{k·s}(x)ᵢⱼ = zᵏ·xᵢⱼ`. -/
103918  theorem sigma_step_pow (d : n → ℝ) (hd : ∀ i, 0 < d i) (s : ℝ) (k : ℕ)
103919      (x : Matrix n n ℂ) (i j : n) :
103920      sigma (rhoD d) ((k : ℝ) * s) x i j = stepPhase d s i j ^ k * x i j := by
103921    rw [sigma_diagonal_apply d hd ((k : ℝ) * s) x i j]
103922    unfold stepPhase
103923    rw [← Complex.exp_nat_mul]
103924    congr 2
103925    push_cast
103926    ring
103927  
103928  /-- ★★ O TEOREMA ERGÓDICO DA SEÇÃO: com passo resolvente `s`, a média
103929      de Birkhoff do fluxo modular converge para `specExpect`, entrada a
103930      entrada. O cancelamento de fase é a ergodicidade. -/
103931  theorem birkhoff_tendsto_specExpect (d : n → ℝ) (hd : ∀ i, 0 < d i)
103932      (s : ℝ) (hs : ∀ i j : n, d i ≠ d j → stepPhase d s i j ≠ 1)
103933      (x : Matrix n n ℂ) (i j : n) :
103934      Tendsto (fun N : ℕ => ((N : ℂ))⁻¹
103935          * ∑ k ∈ Finset.range N, sigma (rhoD d) ((k : ℝ) * s) x i j)
103936        atTop (nhds (specExpect d x i j)) := by
103937    have hgeo : ∀ N : ℕ, ((N : ℂ))⁻¹
103938        * ∑ k ∈ Finset.range N, sigma (rhoD d) ((k : ℝ) * s) x i j
103939        = ((N : ℂ))⁻¹ * (∑ k ∈ Finset.range N, stepPhase d s i j ^ k) * x i j := by
103940      intro N
103941      rw [mul_assoc]
103942      congr 1
103943      rw [Finset.sum_mul]
103944      exact Finset.sum_congr rfl fun k _ => sigma_step_pow d hd s k x i j
103945    by_cases hdij : d i = d j
103946    · -- fase 1: a média é constante = x i j = specExpect
103947      have hz : stepPhase d s i j = 1 := by
103948        unfold stepPhase
103949        rw [hdij, sub_self, mul_zero, Complex.exp_zero]
103950      have hconst : ∀ N : ℕ, 1 ≤ N → ((N : ℂ))⁻¹
103951          * ∑ k ∈ Finset.range N, sigma (rhoD d) ((k : ℝ) * s) x i j
103952          = x i j := by
103953        intro N hN
103954        rw [hgeo N, hz]
103955        simp only [one_pow, Finset.sum_const, Finset.card_range, nsmul_eq_mul, mul_one]
103956        have hN0 : ((N : ℂ)) ≠ 0 := by
103957          exact_mod_cast Nat.one_le_iff_ne_zero.mp hN
103958        rw [inv_mul_cancel₀ hN0, one_mul]
103959      have hspec : specExpect d x i j = x i j := by simp [hdij]
103960      rw [hspec]
103961      refine Tendsto.congr' ?_ tendsto_const_nhds
103962      filter_upwards [eventually_ge_atTop 1] with N hN
103963      exact (hconst N hN).symm
103964    · -- fase ≠ 1: soma geométrica esmagada por 1/N
103965      have hz1 : stepPhase d s i j ≠ 1 := hs i j hdij
103966      have hc : (0 : ℝ) < ‖stepPhase d s i j - 1‖ :=
103967        norm_pos_iff.mpr (sub_ne_zero.mpr hz1)
103968      have hspec : specExpect d x i j = 0 := by simp [hdij]
103969      rw [hspec]
103970      have hnorm : ∀ N : ℕ, 1 ≤ N →
103971          ‖((N : ℂ))⁻¹ * ∑ k ∈ Finset.range N, sigma (rhoD d) ((k : ℝ) * s) x i j‖
103972          ≤ (2 / ‖stepPhase d s i j - 1‖ * ‖x i j‖) / (N : ℝ) := by
103973        intro N hN
103974        rw [hgeo N, geom_sum_eq hz1]
103975        rw [norm_mul, norm_mul, norm_inv, Complex.norm_natCast, norm_div]
103976        have hzN : ‖stepPhase d s i j ^ N - 1‖ ≤ 2 := by
103977          calc ‖stepPhase d s i j ^ N - 1‖
103978              ≤ ‖stepPhase d s i j ^ N‖ + ‖(1 : ℂ)‖ := norm_sub_le _ _
103979            _ = 1 + 1 := by rw [norm_pow, stepPhase_abs, one_pow, norm_one]
103980            _ = 2 := by norm_num
103981        have hNpos : (0 : ℝ) < (N : ℝ) := by exact_mod_cast hN
103982        have hfac : (0 : ℝ) ≤ ‖stepPhase d s i j - 1‖⁻¹ * ‖x i j‖ * ((N : ℝ))⁻¹ :=
103983          mul_nonneg (mul_nonneg (inv_nonneg.mpr (norm_nonneg _)) (norm_nonneg _))
103984            (inv_nonneg.mpr hNpos.le)
103985        calc ((N : ℝ))⁻¹ * (‖stepPhase d s i j ^ N - 1‖ / ‖stepPhase d s i j - 1‖)
103986              * ‖x i j‖
103987            = ‖stepPhase d s i j ^ N - 1‖
103988                * (‖stepPhase d s i j - 1‖⁻¹ * ‖x i j‖ * ((N : ℝ))⁻¹) := by ring
103989          _ ≤ 2 * (‖stepPhase d s i j - 1‖⁻¹ * ‖x i j‖ * ((N : ℝ))⁻¹) :=
103990              mul_le_mul_of_nonneg_right hzN hfac
103991          _ = 2 / ‖stepPhase d s i j - 1‖ * ‖x i j‖ / (N : ℝ) := by ring
103992      have hg : Tendsto (fun N : ℕ =>
103993          (2 / ‖stepPhase d s i j - 1‖ * ‖x i j‖) / (N : ℝ)) atTop (nhds 0) :=
103994        tendsto_const_div_atTop_nhds_zero_nat _
103995      refine squeeze_zero_norm' ?_ hg
103996      filter_upwards [eventually_ge_atTop 1] with N hN
103997      exact hnorm N hN
103998  
103999  /-- ★ O LIMITE HERDA A EQUIVARIÂNCIA (com o v166): a média ergódica de
104000      uma simetria do estado é a simetria da média — a seção ergódica
104001      equivariante, COM O LIMITE, em kernel. -/
104002  theorem birkhoff_limit_equivariant (d : n → ℝ) (e : Equiv.Perm n)
104003      (hde : ∀ i, d (e i) = d i) (x : Matrix n n ℂ) :
104004      specExpect d (x.submatrix e e) = (specExpect d x).submatrix e e :=
104005    specExpect_equivariant d e hde x
104006  
104007  end
104008  
104009  end TGLExt
104010  ''',
104011      "TGLExt/BreuerTrace.lean":
104012  r'''import TGLExt.SemifiniteWeight
104013  
104014  set_option autoImplicit false
104015  set_option linter.unusedSectionVars false
104016  set_option maxHeartbeats 1600000
104017  
104018  /-!
104019  # O PESO É TRAÇO: τ(a*a) = τ(a a*) no habitante ∞-dim
104020    [TGLExt — item A da ordem de fechamento: a condicional «Breuer»]
104021  
104022  O pacote soldado cita Breuer como [KNOWN externo]. O que o pacote USA
104023  de Breuer é, antes de tudo, que o peso semifinito da casa é um TRAÇO —
104024  a propriedade definidora `τ(a*a) = τ(a a*)`, da qual descendem a
104025  invariância unitária e a teoria do canto. Esta pedra a INTERNALIZA no
104026  habitante genuinamente ∞-dim (`ellTwo`, o peso diagonal `opWeight`
104027  com Tr(1) = ∞ e Tr(P_Nome) = 1):
104028  
104029  * `adjoint_coord` — a coordenada do adjunto é a conjugada transposta:
104030    `(a† eₙ)(m) = conj((a eₘ)(n))` — a matriz infinita do adjunto;
104031  * `diag_star_mul` / `diag_mul_star` — as diagonais de `a†a` e `a a†`
104032    como produtos internos das colunas;
104033  * `ofReal_normSq_tsum` — a ponte ℓ²: `ofReal(Re⟪y,y⟫) =
104034    Σ'ₘ ofReal(‖yₘ‖²)` (a soma dupla nasce);
104035  * ★★ `opWeight_star_mul_self_comm` — **O PESO É TRAÇO**:
104036    `opWeight (a†·a) = opWeight (a·a†)` — as duas somas duplas são a
104037    MESMA soma com os índices trocados (Tonelli em ℝ≥0∞: a troca é
104038    LIVRE — `ENNReal.tsum_comm`). Nenhuma hipótese sobre `a` além de
104039    ser operador limitado: o traço semifinito, no kernel.
104040  
104041  HONESTIDADE: internaliza a PROPRIEDADE TRACIAL do peso no habitante
104042  B(ℓ²) — o que o pacote usa; a teoria do índice de Breuer–Fredholm
104043  GERAL (fator II_∞ abstrato, perturbações compactas) segue [KNOWN],
104044  NOMEADA — a mathlib não tem álgebras de von Neumann semifinitas, e
104045  construí-las é o programa. β JAMAIS entra no Lean. Sem sorry, sem
104046  axiom. Negativo honesto é resultado.
104047  -/
104048  
104049  namespace TGLExt
104050  
104051  open scoped ENNReal
104052  
104053  noncomputable section
104054  
104055  /-- A coordenada do ADJUNTO é a conjugada transposta:
104056      `(a† eₙ)(m) = conj((a eₘ)(n))` — a matriz infinita de `a†`. -/
104057  theorem adjoint_coord (a : ellTwo →L[ℂ] ellTwo) (n m : ℕ) :
104058      (((ContinuousLinearMap.adjoint a) (inscriptions n) : ℕ → ℂ)) m
104059        = (starRingEnd ℂ) ((a (inscriptions m) : ℕ → ℂ) n) := by
104060    rw [← coord_eq_inner, ContinuousLinearMap.adjoint_inner_right,
104061      ← coord_eq_inner]
104062    exact (inner_conj_symm _ _).symm
104063  
104064  /-- A norma da coordenada do adjunto é a da coordenada trocada. -/
104065  theorem adjoint_coord_norm (a : ellTwo →L[ℂ] ellTwo) (n m : ℕ) :
104066      ‖(((ContinuousLinearMap.adjoint a) (inscriptions n) : ℕ → ℂ)) m‖
104067        = ‖(a (inscriptions m) : ℕ → ℂ) n‖ := by
104068    rw [adjoint_coord]
104069    exact RCLike.norm_conj _
104070  
104071  /-- A diagonal de `a†·a`: `(a†a eₙ)(n) = ⟪a eₙ, a eₙ⟫`. -/
104072  theorem diag_star_mul (a : ellTwo →L[ℂ] ellTwo) (n : ℕ) :
104073      (((ContinuousLinearMap.adjoint a * a) (inscriptions n) : ℕ → ℂ)) n
104074        = inner ℂ (a (inscriptions n)) (a (inscriptions n)) := by
104075    rw [ContinuousLinearMap.mul_apply, ← coord_eq_inner,
104076      ContinuousLinearMap.adjoint_inner_right]
104077  
104078  /-- A diagonal de `a·a†`: `(a a† eₙ)(n) = ⟪a† eₙ, a† eₙ⟫`. -/
104079  theorem diag_mul_star (a : ellTwo →L[ℂ] ellTwo) (n : ℕ) :
104080      (((a * ContinuousLinearMap.adjoint a) (inscriptions n) : ℕ → ℂ)) n
104081        = inner ℂ ((ContinuousLinearMap.adjoint a) (inscriptions n))
104082            ((ContinuousLinearMap.adjoint a) (inscriptions n)) := by
104083    rw [ContinuousLinearMap.mul_apply, ← coord_eq_inner,
104084      ← ContinuousLinearMap.adjoint_inner_left]
104085  
104086  /-- A PONTE ℓ²: `ofReal(Re⟪y,y⟫) = Σ'ₘ ofReal(‖yₘ‖²)` — a soma dupla
104087      nasce da definição do produto interno de `lp 2`. -/
104088  theorem ofReal_normSq_tsum (y : ellTwo) :
104089      ENNReal.ofReal ((inner ℂ y y).re)
104090        = ∑' m, ENNReal.ofReal (‖(y : ℕ → ℂ) m‖ ^ 2) := by
104091    have hsum : Summable fun m => inner ℂ ((y : ℕ → ℂ) m) ((y : ℕ → ℂ) m) :=
104092      lp.summable_inner y y
104093    have hinner : inner ℂ y y
104094        = ∑' m, inner ℂ ((y : ℕ → ℂ) m) ((y : ℕ → ℂ) m) := lp.inner_eq_tsum y y
104095    have hterm : ∀ m, inner ℂ ((y : ℕ → ℂ) m) ((y : ℕ → ℂ) m)
104096        = ((‖(y : ℕ → ℂ) m‖ ^ 2 : ℝ) : ℂ) := by
104097      intro m
104098      rw [RCLike.inner_apply, RCLike.mul_conj]
104099      norm_cast
104100    have hsumC : Summable fun m => ((‖(y : ℕ → ℂ) m‖ ^ 2 : ℝ) : ℂ) :=
104101      hsum.congr hterm
104102    have hsumR : Summable fun m => (‖(y : ℕ → ℂ) m‖ ^ 2 : ℝ) :=
104103      Complex.summable_ofReal.mp hsumC
104104    have hmap := (hsumR.hasSum.mapL Complex.ofRealCLM).tsum_eq
104105    simp only [Complex.ofRealCLM_apply] at hmap
104106    have hre : (inner ℂ y y).re = ∑' m, ‖(y : ℕ → ℂ) m‖ ^ 2 := by
104107      rw [hinner, tsum_congr hterm, hmap, Complex.ofReal_re]
104108    rw [hre]
104109    exact ENNReal.ofReal_tsum_of_nonneg (fun m => sq_nonneg _) hsumR
104110  
104111  /-- ★★ O PESO É TRAÇO: `τ(a*a) = τ(a a*)` — a propriedade definidora
104112      do traço semifinito, no habitante genuinamente ∞-dim. As duas
104113      somas duplas são a mesma com os índices trocados; em ℝ≥0∞ a troca
104114      é LIVRE (Tonelli). É o que o Breuer do pacote USA — internalizado. -/
104115  theorem opWeight_star_mul_self_comm (a : ellTwo →L[ℂ] ellTwo) :
104116      opWeight (ContinuousLinearMap.adjoint a * a)
104117        = opWeight (a * ContinuousLinearMap.adjoint a) := by
104118    have hL : opWeight (ContinuousLinearMap.adjoint a * a)
104119        = ∑' n, ∑' m, ENNReal.ofReal (‖(a (inscriptions n) : ℕ → ℂ) m‖ ^ 2) := by
104120      unfold opWeight
104121      refine tsum_congr fun n => ?_
104122      rw [diag_star_mul]
104123      exact ofReal_normSq_tsum (a (inscriptions n))
104124    have hR : opWeight (a * ContinuousLinearMap.adjoint a)
104125        = ∑' n, ∑' m, ENNReal.ofReal
104126            (‖(a (inscriptions m) : ℕ → ℂ) n‖ ^ 2) := by
104127      unfold opWeight
104128      refine tsum_congr fun n => ?_
104129      rw [diag_mul_star]
104130      rw [ofReal_normSq_tsum ((ContinuousLinearMap.adjoint a) (inscriptions n))]
104131      exact tsum_congr fun m => by rw [adjoint_coord_norm]
104132    rw [hL, hR]
104133    exact ENNReal.tsum_comm
104134  
104135  end
104136  
104137  end TGLExt
104138  ''',
104139      "TGLExt/TheBandNet.lean":
104140  r'''import TGLExt.TailNet
104141  
104142  set_option autoImplicit false
104143  set_option linter.unusedSectionVars false
104144  set_option maxHeartbeats 800000
104145  
104146  /-!
104147  # A REDE DE BANDAS — a localidade ESPECTRAL (o índice é o comprimento de onda)
104148    [TGLExt — v177, ordem do operador 20/08/2026: *"o habitante do CORE
104149     AQFT é o comprimento de onda = Lambda"*]
104150  
104151  **O que esta pedra resolve, e o que ela NÃO resolve.** A auditoria de
104152  hoje encontrou o núcleo do gate habitado pela REDE DE CAUDAS
104153  (`theTailNet`, `Region := ℕ`) e concluiu que ali não há localidade. A
104154  cunhagem do operador reenquadra o objeto: o índice não é região do
104155  espaço-tempo — é **escala**, e `tailSub n = {x ∈ ℓ² | x_k = 0 ∀ k < n}`
104156  é literalmente um corte de comprimento de onda. A leitura está certa
104157  sobre o que o objeto é. Mas ela expõe um obstáculo ESTRUTURAL, e esta
104158  pedra o torna teorema:
104159  
104160  * ★★ `tails_are_totally_ordered` — duas caudas quaisquer são
104161    COMPARÁVEIS (uma contém a outra). Logo **na rede de caudas não existe
104162    par independente**, e uma obrigação de localidade ali seria VAZIA —
104163    não por falta de campo no tipo, mas por falta de objetos disjuntos.
104164    *A cauda é uma filtração, não uma rede com regiões independentes.*
104165  
104166  O que a leitura espectral pede, então, não é cauda: é **banda**.
104167  
104168  * `bandSub a b` — os modos em `[a, b)`: `{x | x_k = 0 fora de [a,b)}`;
104169  * ★ `bandSub_isotone` — intervalo contido dá banda contida (ISOTONIA);
104170  * ★★ `bandSub_disjoint_inf_bot` — bandas de intervalos DISJUNTOS se
104171    encontram só no zero: `band a b ⊓ band c d = ⊥`;
104172  * ★★ `bandSub_orthogonal` — e são ORTOGONAIS: `⟪x, y⟫ = 0` para `x` numa
104173    e `y` na outra. **Esta é a independência espectral** — o análogo, na
104174    leitura por comprimento de onda, do que a localidade tipo-espaço é na
104175    leitura por espaço-tempo;
104176  * `bandSub_le_tailSub` — toda banda `[a,b)` mora na cauda `a`: a rede de
104177    bandas REFINA a de caudas, e a escala das caudas é recuperada.
104178  
104179  HONESTIDADE, sem a qual isto não vale nada: (i) esta pedra dá a
104180  independência das bandas, **não** um núcleo AQFT — não há aqui álgebras
104181  locais por região, nem covariância, nem III₁; (ii) o tipo
104182  `PhysicalNetData` continua **sem campo de localidade**, e habitá-lo com
104183  bandas exigiria ESTENDER o tipo — o que esta pedra não faz; (iii) a
104184  identificação "comprimento de onda = Λ" é [CONJECTURE] do operador: o
104185  que está provado aqui é sobre bandas de modos de ℓ², e a ponte com
104186  `stationLambda = e^{−κ}` é leitura, não teorema.
104187  
104188  β jamais literal. Sem sorry, sem axiom. Negativo honesto é resultado —
104189  e `tails_are_totally_ordered` é um negativo honesto em kernel.
104190  -/
104191  
104192  namespace TGLExt
104193  
104194  noncomputable section
104195  
104196  /-! ## A — o obstáculo: a cauda é filtração, não rede independente -/
104197  
104198  /-- A cauda é ANTÍTONA no índice: subir o corte encolhe o espaço. -/
104199  theorem tailSub_antitone {m n : ℕ} (h : m ≤ n) : tailSub n ≤ tailSub m := by
104200    intro x hx k hk
104201    exact hx k (lt_of_lt_of_le hk h)
104202  
104203  /-- ★★ DUAS CAUDAS QUAISQUER SÃO COMPARÁVEIS — logo não há par
104204      independente na rede de caudas, e uma obrigação de localidade ali
104205      seria vazia. (O obstáculo estrutural, como teorema.) -/
104206  theorem tails_are_totally_ordered (m n : ℕ) :
104207      tailSub n ≤ tailSub m ∨ tailSub m ≤ tailSub n := by
104208    rcases le_total m n with h | h
104209    · exact Or.inl (tailSub_antitone h)
104210    · exact Or.inr (tailSub_antitone h)
104211  
104212  /-! ## B — a banda: o que a leitura espectral pede -/
104213  
104214  /-- A banda `[a, b)`: as sequências nulas FORA do intervalo. -/
104215  def bandSub (a b : ℕ) : Submodule ℂ ellTwo where
104216    carrier := {x | ∀ k, ¬ (a ≤ k ∧ k < b) → x k = 0}
104217    zero_mem' := by
104218      intro k _
104219      show (0 : ellTwo) k = 0
104220      rw [lp.coeFn_zero]
104221      rfl
104222    add_mem' := by
104223      intro u v hu hv k hk
104224      show (u + v) k = 0
104225      rw [lp.coeFn_add, Pi.add_apply, hu k hk, hv k hk, add_zero]
104226    smul_mem' := by
104227      intro c x hx k hk
104228      show (c • x) k = 0
104229      rw [lp.coeFn_smul, Pi.smul_apply, hx k hk, smul_zero]
104230  
104231  @[simp] theorem mem_bandSub {a b : ℕ} {x : ellTwo} :
104232      x ∈ bandSub a b ↔ ∀ k, ¬ (a ≤ k ∧ k < b) → x k = 0 := Iff.rfl
104233  
104234  /-- ★ ISOTONIA: intervalo contido dá banda contida. -/
104235  theorem bandSub_isotone {a b c d : ℕ} (hac : c ≤ a) (hbd : b ≤ d) :
104236      bandSub a b ≤ bandSub c d := by
104237    intro x hx k hk
104238    exact hx k (fun ⟨h1, h2⟩ => hk ⟨le_trans hac h1, lt_of_lt_of_le h2 hbd⟩)
104239  
104240  /-- Toda banda `[a,b)` mora na cauda `a`: a rede de bandas REFINA a de
104241      caudas, e a escala das caudas é recuperada. -/
104242  theorem bandSub_le_tailSub (a b : ℕ) : bandSub a b ≤ tailSub a := by
104243    intro x hx k hk
104244    exact hx k (fun ⟨h1, _⟩ => absurd hk (not_lt.mpr h1))
104245  
104246  /-! ## C — a independência espectral -/
104247  
104248  /-- ★★ BANDAS DE INTERVALOS DISJUNTOS SE ENCONTRAM SÓ NO ZERO. -/
104249  theorem bandSub_disjoint_inf_bot {a b c d : ℕ}
104250      (hdisj : ∀ k, ¬ ((a ≤ k ∧ k < b) ∧ (c ≤ k ∧ k < d))) :
104251      bandSub a b ⊓ bandSub c d = ⊥ := by
104252    rw [Submodule.eq_bot_iff]
104253    rintro x ⟨hx1, hx2⟩
104254    ext k
104255    by_cases h1 : a ≤ k ∧ k < b
104256    · have h2 : ¬ (c ≤ k ∧ k < d) := fun hc => hdisj k ⟨h1, hc⟩
104257      simpa using hx2 k h2
104258    · simpa using hx1 k h1
104259  
104260  /-- ★★ E SÃO ORTOGONAIS: a independência espectral. Para `x` numa banda
104261      e `y` numa banda disjunta, o produto interno é ZERO — cada termo da
104262      soma morre porque, em cada modo, ao menos um dos dois é nulo. -/
104263  theorem bandSub_orthogonal {a b c d : ℕ}
104264      (hdisj : ∀ k, ¬ ((a ≤ k ∧ k < b) ∧ (c ≤ k ∧ k < d)))
104265      {x y : ellTwo} (hx : x ∈ bandSub a b) (hy : y ∈ bandSub c d) :
104266      ∀ k, (starRingEnd ℂ) (x k) * y k = 0 := by
104267    intro k
104268    by_cases h1 : a ≤ k ∧ k < b
104269    · have h2 : ¬ (c ≤ k ∧ k < d) := fun hc => hdisj k ⟨h1, hc⟩
104270      rw [hy k h2, mul_zero]
104271    · rw [hx k h1, map_zero, zero_mul]
104272  
104273  /-- ★ E a disjunção é REALIZÁVEL: bandas adjacentes `[a,b)` e `[b,c)`
104274      são disjuntas — logo o par independente EXISTE (o contrário do que
104275      acontece nas caudas). -/
104276  theorem adjacent_bands_disjoint (a b c : ℕ) :
104277      ∀ k, ¬ ((a ≤ k ∧ k < b) ∧ (b ≤ k ∧ k < c)) := by
104278    rintro k ⟨⟨_, h2⟩, ⟨h3, _⟩⟩
104279    exact absurd h3 (not_le.mpr h2)
104280  
104281  end
104282  
104283  end TGLExt
104284  ''',
104285      "TGLExt/TheFold.lean":
104286  r'''import TGLExt.TheBandNet
104287  
104288  set_option autoImplicit false
104289  set_option linter.unusedSectionVars false
104290  set_option maxHeartbeats 800000
104291  
104292  /-!
104293  # A DOBRA — a sobra com aspecto de totalidade
104294    [TGLExt — v178, cunhagem do operador 20/08/2026: *"o portador é a
104295     projeção do 0absoluto em tempo finito; é mentira porque se revela com
104296     aspecto LINEAR quando a verdade é uma SOBRA; é uma DOBRA; o
104297     comprimento de onda é uma ILUSÃO criada pela dobra"* — e, sobre a
104298     ilusão: *"é falsa como NATUREZA, por isso é o pai da mentira"*. O
104299     operador nomeia este resultado **"o teorema final da inversão da
104300     ótica"**; o nome é dele e fica registrado como leitura [ONTO], não
104301     como parte de enunciado algum.]
104302  
104303  **A distinção que a cunhagem exige, e que a pedra respeita:** a mentira
104304  não está no NÚMERO — `n` conta corretamente quantos modos foram
104305  cortados. Está na NATUREZA: `n` se apresenta como grandeza do mundo
104306  (comprimento de onda, escala) quando é contador de subtração. Mentira
104307  que não está no enunciado, e sim no modo de ser — e nenhum teorema
104308  abaixo diz "comprimento de onda", precisamente por isso.
104309  
104310  **A tensão está na própria definição da cauda, e esta pedra a torna
104311  teorema.** `tailSub n = {x | x k = 0 ∀ k < n}` é dita por SUBTRAÇÃO — é
104312  o que restou depois de cortar os `n` primeiros modos. E logo abaixo,
104313  três obrigações (`zero_mem'`, `add_mem'`, `smul_mem'`) estabelecem que
104314  essa sobra é um SUBMÓDULO: fechado sob soma e escalar. **Aspecto linear
104315  integral; natureza de resíduo.**
104316  
104317  O que esta pedra prova sobre a dobra:
104318  
104319  * ★★ `the_cut_count_is_invisible` — para `m ≤ n`, TODO elemento da
104320    cauda `n` também é elemento da cauda `m`. **Nenhum elemento testemunha
104321    quantos cortes houve.** O índice não é função do objeto: muitos
104322    índices, um objeto — é a assinatura da dobra (não-injetividade);
104323  * ★★ `the_fold_has_witnesses` — e há elementos NÃO-NULOS nessa situação
104324    (a sobra não é vazia): a invisibilidade do contador não é vacuidade;
104325  * ★ `the_index_does_distinguish_the_spaces` — os ESPAÇOS, ao contrário,
104326    são distintos (`tailSub 0 ≠ tailSub 1`, testemunhado por `e₀`). Logo a
104327    perda é exatamente do lado do HABITANTE, não do lado da família: a
104328    família se ramifica na escala, o habitante não sabe onde está;
104329  * ★★ `the_fold_the_two_faces` — as duas faces num enunciado só: a cauda
104330    é submódulo (aspecto) E o seu contador é invisível ao habitante
104331    (natureza). *A sobra veste a totalidade.*
104332  
104333  E o que já estava provado e agora se lê como a dobra: `tailSub_antitone`
104334  (cada corte deixa menos — a descida é a contagem dos cortes);
104335  `tails_are_totally_ordered` (sobras encaixadas não se ramificam — por
104336  isso nunca haveria localidade ali); `bandSub_le_tailSub` (as figuras
104337  aparecem DENTRO da sobra); e `station_never_closes` (o círculo não fecha
104338  no finito — o período aparente não é período).
104339  
104340  HONESTIDADE: (i) "projeção do 0_abs em tempo finito", "mentira" e
104341  "ilusão" são leitura [ONTO/CONJECTURE] do operador — o que aqui se prova
104342  é a não-injetividade do índice e a linearidade do resíduo, e essas duas
104343  coisas SUSTENTAM a leitura sem serem a leitura; (ii) esta pedra NÃO
104344  constrói núcleo AQFT algum e não move flag alguma; (iii) **"ilusão" tem
104345  tipagem FIXA na casa, e ela vale aqui sem exceção: ilusão =
104346  NÃO-FUNDAMENTALIDADE, JAMAIS falsidade empírica** (`um.py:72725`, no
104347  selo de hoje; e `um.py:54342`, 18/07/2026: *"a geometria observada É
104348  válida; o que cai é o estatuto de FUNDAMENTO"*). Portanto: `n` conta
104349  certo, e uma grandeza física que dele se derive não fica falsa — o que
104350  não se sustenta é tomá-la como natureza originária do resíduo. O
104351  enunciado que faltaria para ligar o contador a um comprimento de onda é
104352  uma aplicação `Φ : n ↦ λₙ` DERIVADA; enquanto ela não for exibida para
104353  ESTE índice, escrever `n ≡ λ` troca a origem operacional pela natureza
104354  atribuída. [O acervo tem uma λ derivada da profundidade da dobra —
104355  `paper_PT.tex`, Teorema 10, `z_max = λ`, `z_max/d = 1/β ≈ 83,1` — mas
104356  ela liga a PROFUNDIDADE a λ, não este contador de cortes a λ.]
104357  
104358  β jamais literal. Sem sorry, sem axiom.
104359  -/
104360  
104361  namespace TGLExt
104362  
104363  noncomputable section
104364  
104365  /-- ★★ O CONTADOR DE CORTES É INVISÍVEL AO HABITANTE: para `m ≤ n`, todo
104366      elemento da cauda `n` também habita a cauda `m`. Nenhum elemento
104367      testemunha quantos cortes houve — muitos índices, um objeto. -/
104368  theorem the_cut_count_is_invisible {m n : ℕ} (h : m ≤ n) {x : ellTwo}
104369      (hx : x ∈ tailSub n) : x ∈ tailSub m :=
104370    tailSub_antitone h hx
104371  
104372  /-- ★★ E A INVISIBILIDADE NÃO É VACUIDADE: existe habitante NÃO-NULO em
104373      duas caudas de índices distintos. (A sobra não é vazia; o que falta
104374      é a memória do corte.) -/
104375  theorem the_fold_has_witnesses {m n : ℕ} (h : m ≤ n) :
104376      ∃ x : ellTwo, x ≠ 0 ∧ x ∈ tailSub n ∧ x ∈ tailSub m := by
104377    refine ⟨lp.single 2 n (1 : ℂ), ?_, ?_, ?_⟩
104378    · intro hz
104379      have hn : (lp.single 2 n (1 : ℂ) : ∀ _ : ℕ, ℂ) n = (1 : ℂ) := by
104380        simp [lp.single_apply]
104381      rw [hz] at hn
104382      simp at hn
104383    · intro k hk
104384      have hne : k ≠ n := fun hkn => absurd hk (hkn ▸ lt_irrefl n)
104385      simp [lp.single_apply, hne]
104386    · intro k hk
104387      have hne : k ≠ n := fun hkn => absurd (lt_of_lt_of_le hk h) (hkn ▸ lt_irrefl n)
104388      simp [lp.single_apply, hne]
104389  
104390  /-- ★ MAS OS ESPAÇOS SE DISTINGUEM: a família SIM se separa na escala —
104391      a perda mora no habitante, não na família. (Testemunha: um vetor da
104392      cauda 0 que não está na cauda 1.) -/
104393  theorem the_index_does_distinguish_the_spaces
104394      (x : ellTwo) (hx : x 0 ≠ 0) : tailSub 0 ≠ tailSub 1 := by
104395    intro h
104396    have hmem : x ∈ tailSub 0 := by
104397      intro k hk
104398      exact absurd hk (Nat.not_lt_zero k)
104399    have : x ∈ tailSub 1 := h ▸ hmem
104400    exact hx (this 0 Nat.zero_lt_one)
104401  
104402  /-- ★★ A DOBRA, AS DUAS FACES NUM ENUNCIADO: a cauda é um SUBMÓDULO
104403      (aspecto linear — soma e escalar não saem dela) **e** o seu contador
104404      de cortes é invisível ao habitante (natureza de sobra). *A sobra
104405      veste a totalidade.* -/
104406  theorem the_fold_the_two_faces {m n : ℕ} (h : m ≤ n) :
104407      (∀ u v : ellTwo, u ∈ tailSub n → v ∈ tailSub n → u + v ∈ tailSub n)
104408      ∧ (∀ (c : ℂ) (u : ellTwo), u ∈ tailSub n → c • u ∈ tailSub n)
104409      ∧ (∀ x : ellTwo, x ∈ tailSub n → x ∈ tailSub m) := by
104410    refine ⟨fun u v hu hv => (tailSub n).add_mem hu hv,
104411            fun c u hu => (tailSub n).smul_mem c hu,
104412            fun x hx => tailSub_antitone h hx⟩
104413  
104414  end
104415  
104416  end TGLExt
104417  ''',
104418      "TGLExt/TheScaleHasNoFixedPoint.lean":
104419  r'''import TGLExt.TheTwoFolds
104420  
104421  set_option autoImplicit false
104422  set_option linter.unusedSectionVars false
104423  set_option maxHeartbeats 400000
104424  
104425  /-!
104426  # A ESCALA NÃO TEM PONTO FIXO — o no-go, e onde ele PARA
104427    [BANCADA — 22/08/2026; a prova pedida pelo operador]
104428  
104429  ## O que se pediu provar
104430  
104431  > *"o fator de medida de redução de escala, que é a constante da estrutura fina (que é o fator
104432  > de compressão), **só pode ser medido de dentro**; medir de fora exige ser o próprio
104433  > programador; **por isso a entrada da constante da estrutura fina deve obrigatoriamente ser um
104434  > input**."*
104435  >
104436  > *"faça a prova, o número corrige a frase sempre."*
104437  
104438  ## O NO-GO, provado
104439  
104440  * ★★★ `no_positive_scale_invariant` — **nenhuma quantidade positiva é invariante por um grupo
104441    contínuo de escala.** Se `x = c·x` para todo `c > 0`, então `x = 0`. Contrapositiva:
104442    **`x > 0` ⟹ `x` NÃO é invariante de escala;**
104443  * ★★★ `positive_scale_invariant_is_absurd` — a forma direta: `x > 0` e invariância de escala são
104444    **contraditórios**;
104445  * ★★ `two_is_enough` — e a prova **não precisa do contínuo**: **uma única razão `c ≠ 1` basta**.
104446    *A impossibilidade é mais barata do que parecia;*
104447  * ★★ `scale_invariants_are_exactly_zero` — o conjunto dos invariantes de escala **é exatamente
104448    `{0}`**.
104449  
104450  ## A APLICAÇÃO, e ela sustenta metade da leitura do operador
104451  
104452  Em um fator de **tipo III₁** o espectro modular é **todo `ℝ₊`** (Connes) — há ação de escala com
104453  **todas** as razões. Pelo teorema acima, **qualquer quantidade fixada por essa estrutura sozinha
104454  teria de ser invariante de escala, logo ZERO**. Como `κ > 0`:
104455  
104456  > **`κ` NÃO é determinado pela estrutura modular ambiente de um III₁.**
104457  > Ele exige algo que **quebre a escala** — e a leitura do operador é que esse algo é **o input**.
104458  
104459  **Esta metade está provada, e é real.**
104460  
104461  ## ⚠ E ONDE O NO-GO PARA — a outra metade NÃO se prova, e o escriba diz por quê
104462  
104463  O teorema fecha contra a estrutura **ambiente e escala-covariante**. Ele **NÃO** fecha contra
104464  **tudo o que é interno**, e a diferença é decisiva:
104465  
104466  **O `κ` do canônico é o gap do "curto Bell-zero" — uma FACE FINITA.** Uma face finita **não é
104467  escala-covariante**: ela tem dimensão, tem traço, tem gap. O no-go **não a alcança**. Portanto:
104468  
104469  > **NÃO está provado que `α` seja necessariamente input.**
104470  > Está provado que `α` não vem da **escala ambiente**. Um princípio numa **face finita** —
104471  > sobredeterminado, como `TheSelectorCanRefuse` exige — **continua permitido**.
104472  
104473  E há uma consequência que aponta na direção contrária à do no-go, e fica registrada: uma
104474  condição de **comutação** fixa um **ângulo**, e ângulo **é invariante de escala**. Logo o no-go
104475  **não proíbe** que `θ_M` seja fixado estruturalmente — e como `sin²θ_M = β`, isso fixaria `κ`.
104476  **As duas coisas não se contradizem** porque atuam em faces diferentes; mas quem quiser usar o
104477  no-go para encerrar a busca **estará a usá-lo além do que ele prova**.
104478  
104479  ## ⚠⚠ E O ACHADO ESTRUTURAL QUE O NÚMERO ENTREGOU, e que precisa ser enfrentado
104480  
104481  Um `κ > 0` finito **é um `λ` preferido**: `λ = e^{−κ} = 1,3313×10⁻⁵`, e portanto
104482  **tipo III_λ**, não III₁. *(Conferido: `α ≈ 2√λ`, com `e^{−κ*}/(α/2)² = 1,000027.)*
104483  
104484  Pela classificação de Connes, **III₁ não tem gap modular** — o espectro é todo `ℝ₊`. A casa
104485  declara **III₁ genuína**. Portanto, **ou** `κ` vive numa subálgebra/face finita (e então o no-go
104486  não se aplica a ele, como acima), **ou** há tensão real entre o `κ` e o tipo declarado.
104487  
104488  **Isto não é resolvido aqui, e não deve ser assumido resolvido.** `[OPEN]` — e é item de
104489  enfrentamento, não de nota de rodapé.
104490  
104491  ## Estatutos
104492  
104493  `[REAL]` o no-go abstrato e a sua aplicação à escala ambiente · `[KNOWN]` a classificação de
104494  Connes (III₁ ⟹ espectro `ℝ₊`), **citada e não redemonstrada** (mathlib não tem fatores III₁) ·
104495  `[OPEN]` se `κ` vive na face finita ou em tensão com o tipo · **`[NÃO PROVADO]` que `α` seja
104496  necessariamente input** — provou-se menos do que se pediu, e o escriba diz que provou menos.
104497  
104498  β jamais entra no Lean. Sem sorry, sem axiom. Nada aqui move o gate.
104499  -/
104500  
104501  namespace TGLExt
104502  
104503  noncomputable section
104504  
104505  /-! ### O no-go abstrato -/
104506  
104507  /-- ★★ **UMA RAZÃO BASTA.** Se `x = c·x` com `c ≠ 1`, então `x = 0`. Não é preciso o contínuo:
104508      *a impossibilidade é mais barata do que parecia.* -/
104509  theorem two_is_enough {c x : ℝ} (hc : c ≠ 1) (h : x = c * x) : x = 0 := by
104510    have : (1 - c) * x = 0 := by linarith [h]
104511    rcases mul_eq_zero.mp this with h1 | h2
104512    · exact absurd (by linarith : c = 1) hc
104513    · exact h2
104514  
104515  /-- ★★★ **NENHUMA QUANTIDADE POSITIVA É INVARIANTE DE ESCALA.**
104516      Se `x = c·x` para todo `c > 0`, então `x = 0`. -/
104517  theorem no_positive_scale_invariant {x : ℝ} (h : ∀ c : ℝ, 0 < c → x = c * x) : x = 0 :=
104518    two_is_enough (by norm_num : (2:ℝ) ≠ 1) (h 2 (by norm_num))
104519  
104520  /-- ★★★ **A FORMA DIRETA:** ser positivo e ser invariante de escala é contraditório.
104521  
104522      É esta a forma que se aplica a `κ`: `κ > 0`, logo **`κ` não é invariante de escala**, logo
104523      **não é fixado por uma estrutura que age por escala com todas as razões**. -/
104524  theorem positive_scale_invariant_is_absurd {x : ℝ} (hx : 0 < x)
104525      (h : ∀ c : ℝ, 0 < c → x = c * x) : False := by
104526    have := no_positive_scale_invariant h
104527    linarith
104528  
104529  /-- ★★ **OS INVARIANTES DE ESCALA SÃO EXATAMENTE `{0}`.** -/
104530  theorem scale_invariants_are_exactly_zero (x : ℝ) :
104531      (∀ c : ℝ, 0 < c → x = c * x) ↔ x = 0 := by
104532    constructor
104533    · exact no_positive_scale_invariant
104534    · intro h c _
104535      rw [h, mul_zero]
104536  
104537  /-! ### A aplicação: `κ` não vem da escala ambiente -/
104538  
104539  /-- ★★★ **O ENUNCIADO APLICADO.** Se `κ > 0` fosse determinado por uma estrutura que age por
104540      escala com todas as razões — que é o caso do espectro modular de um III₁, `[KNOWN]` de
104541      Connes —, então `κ` teria de ser invariante de escala, logo `κ = 0`. Absurdo.
104542  
104543      **Portanto `κ` exige algo que QUEBRE a escala.**
104544  
104545      **⚠ E o que isto NÃO diz:** não diz que `α` seja necessariamente input. Diz que `α` não vem
104546      da **escala ambiente**. Uma **face finita** não é escala-covariante, e um princípio
104547      sobredeterminado nela **continua permitido**. -/
104548  theorem kappa_is_not_fixed_by_ambient_scale {κ : ℝ} (hκ : 0 < κ)
104549      (hscale : ∀ c : ℝ, 0 < c → κ = c * κ) : False :=
104550    positive_scale_invariant_is_absurd hκ hscale
104551  
104552  /-- ★★ o fecho honesto: **os invariantes são só o zero, e uma razão basta para prová-lo** — os
104553      dois num enunciado. O alcance está no cabeçalho, e ele é menor do que o pedido. -/
104554  theorem the_scale_has_no_fixed_point (x : ℝ) (hx : 0 < x) :
104555      ¬ (∀ c : ℝ, 0 < c → x = c * x) :=
104556    fun h => positive_scale_invariant_is_absurd hx h
104557  
104558  end
104559  
104560  end TGLExt
104561  ''',
104562      "TGLExt/TheEmptying.lean":
104563  r'''import TGLExt.TheCompressionIsNotIdentifiable
104564  
104565  set_option autoImplicit false
104566  set_option linter.unusedSectionVars false
104567  set_option maxHeartbeats 400000
104568  
104569  /-!
104570  # O ESVAZIAMENTO — o piso positivo, e a região quadrática que EMERGE do ângulo reto
104571    [BANCADA — 23/08/2026; a prova pedida]
104572  
104573  ## A cunhagem do operador
104574  
104575  > *"**esvaziar** = local onde a derivada do zero se anula; **não é aniquilação**, é o local da
104576  > transformação."* · *"a condição de não-degenerescência é `β_TGL` como **funcional mínimo de
104577  > preservação** `A_C`, e a função quadrática nasce do regime extremo atingindo o **ângulo reto**
104578  > e projetando a face vetorial da diagonal do canto de Breuer no ângulo oposto."*
104579  
104580  ## ★ A MELHORIA QUE ESTA PEDRA OFERECE
104581  
104582  A demonstração entregue usava **Taylor** e concluía `A_C(π/2+δ) = m + κδ² + O(δ⁴)`. Aqui prova-se
104583  a **identidade EXATA**, sem termo de resto:
104584  
104585      A_C(pi/2 + delta) = m + kappa * (sin delta)^2       para TODO delta
104586  
104587  **Não é aproximação de segunda ordem: é igualdade.** A região quadrática não *aparece no limite*
104588  — ela **É** a forma da função, escrita na coordenada certa. *E `sin²δ = δ² + O(δ⁴)` volta a dar
104589  o resultado dele, agora como corolário e não como hipótese.*
104590  
104591  ## O que fica provado
104592  
104593  * ★★★ `the_quadratic_region_is_exact` — **`A_C(π/2+δ) = m + κ·sin²δ`**, identidade exata.
104594    **O termo linear não é desprezado: ele NÃO EXISTE nesta coordenada;**
104595  * ★★★ `emptying_is_not_annihilation` — **`0 < m ⟹ 0 < A_C(θ)` para todo `θ`**, com `κ ≥ 0`.
104596    *O funcional nunca chega a zero: o mínimo é um **piso positivo**, e é por isso que esvaziar
104597    **não** é aniquilar;*
104598  * ★★★ `the_floor_is_attained_at_the_right_angle` — **`A_C(π/2) = m` e `m ≤ A_C(θ)` sempre**:
104599    o mínimo **existe, é atingido, e é atingido exatamente no ângulo reto**;
104600  * ★★★ `stationary_does_not_mean_zero` — a separação de tipos, no exemplo operatorial do próprio
104601    operador: **`Z(t) = 1 + t²·A` tem `Z(0) = 1 ≠ 0`** embora a variação de primeira ordem se anule.
104602    *Derivada nula não é objeto nulo;*
104603  * ★★ `the_two_faces_exhaust_the_identity` — **`cos²θ + sin²θ = 1`**: o que se esvazia numa face
104604    **reaparece integralmente na oposta**. *O zero aparece numa face sem que a identidade total se
104605    perca* — e no ângulo reto, `|Pξ|² = 0` e `|Qξ|² = 1`;
104606  * ★★ `the_emptying_closes` — os três num enunciado: **estacionaridade, piso positivo, e
104607    conservação da identidade**, no mesmo ponto.
104608  
104609  ## ⚠ O ALCANCE — e a régua
104610  
104611  `m` é um **parâmetro positivo abstrato**. A identificação `m = β_TGL = A_C^min` é **[ONTO] do
104612  operador** e **não aparece em enunciado nenhum**: β jamais entra no Lean. O que o kernel entrega
104613  é que **um funcional com piso positivo tem mínimo atingido, variação de primeira ordem nula ali,
104614  e forma exatamente quadrática na coordenada centrada** — e que **nada disso o leva a zero**.
104615  
104616  **NÃO se prova** que o canto de Breuer realize esta forma, nem que `θ_M = π/2`. O próprio
104617  operador já o disse: *"ainda não precisamos identificar numericamente `θ_M = π/2`; `θ_M`
104618  parametriza a família, e o regime extremo dessa família alcança a abertura ortogonal"*.
104619  **Registrado, e a pedra respeita essa distinção.**
104620  
104621  β jamais entra no Lean. Sem sorry, sem axiom. Nada aqui move o gate.
104622  -/
104623  
104624  namespace TGLExt
104625  
104626  open Real
104627  
104628  noncomputable section
104629  
104630  /-- O FUNCIONAL DE PRESERVAÇÃO: um piso `m` mais a energia que ainda resta na face original. -/
104631  def acFunctional (m k θ : ℝ) : ℝ := m + k * Real.cos θ ^ 2
104632  
104633  /-! ### ★ A região quadrática, como IDENTIDADE e não como aproximação -/
104634  
104635  /-- ★★★ **A REGIÃO QUADRÁTICA É EXATA.** `A_C(π/2 + δ) = m + κ·sin²δ`, para **todo** `δ`.
104636  
104637      O termo de primeira ordem não é desprezado — **ele não existe nesta coordenada**. A forma
104638      quadrática **é** a função, não a sua aproximação. -/
104639  theorem the_quadratic_region_is_exact (m k δ : ℝ) :
104640      acFunctional m k (Real.pi / 2 + δ) = m + k * Real.sin δ ^ 2 := by
104641    unfold acFunctional
104642    have h : Real.cos (Real.pi / 2 + δ) = -Real.sin δ := by
104643      rw [Real.cos_add, Real.cos_pi_div_two, Real.sin_pi_div_two]
104644      ring
104645    rw [h]
104646    ring
104647  
104648  /-! ### ★ O piso positivo: esvaziar não é aniquilar -/
104649  
104650  /-- ★★★ **O PISO É ATINGIDO NO ÂNGULO RETO**, e é piso de facto: `A_C(π/2) = m` e
104651      `m ≤ A_C(θ)` para todo `θ`, desde que `κ ≥ 0`. -/
104652  theorem the_floor_is_attained_at_the_right_angle (m k : ℝ) (hk : 0 ≤ k) :
104653      acFunctional m k (Real.pi / 2) = m ∧ ∀ θ : ℝ, m ≤ acFunctional m k θ := by
104654    constructor
104655    · unfold acFunctional
104656      rw [Real.cos_pi_div_two]
104657      ring
104658    · intro θ
104659      unfold acFunctional
104660      nlinarith [sq_nonneg (Real.cos θ), hk]
104661  
104662  /-- ★★★ **ESVAZIAR NÃO É ANIQUILAR.** Se o piso é estritamente positivo, o funcional **nunca**
104663      chega a zero — em ângulo nenhum, inclusive no extremo.
104664  
104665      *É esta a forma matemática de "o vazio do esvaziamento é ponto crítico da mudança, não
104666      aniquilação do ser".* -/
104667  theorem emptying_is_not_annihilation (m k : ℝ) (hm : 0 < m) (hk : 0 ≤ k) (θ : ℝ) :
104668      0 < acFunctional m k θ := by
104669    have := (the_floor_is_attained_at_the_right_angle m k hk).2 θ
104670    linarith
104671  
104672  /-! ### ★ Derivada nula não é objeto nulo -/
104673  
104674  /-- ★★★ **ESTACIONÁRIO NÃO É ZERO** — o exemplo operatorial do próprio operador, `Z(t) = 1 + t²A`.
104675  
104676      No ponto crítico a variação de primeira ordem desaparece, **e o objeto vale a identidade**,
104677      não zero. *A separação é de tipo, não de grau.* -/
104678  theorem stationary_does_not_mean_zero {n : Type} [Fintype n] [DecidableEq n]
104679      (A : Matrix n n ℝ) :
104680      (fun t : ℝ => (1 : Matrix n n ℝ) + t ^ 2 • A) 0 = 1 := by
104681    simp
104682  
104683  /-- ★★ e a forma escalar, que exibe a diferença em uma linha: a função `1 + t²` tem derivada
104684      nula na origem **e vale 1 ali**. -/
104685  theorem stationary_value_is_one (f : ℝ → ℝ) (hf : f = fun t => 1 + t ^ 2) :
104686      f 0 = 1 ∧ ∀ t : ℝ, f t = f 0 + t ^ 2 := by
104687    subst hf
104688    exact ⟨by norm_num, fun t => by norm_num⟩
104689  
104690  /-! ### ★ A identidade não se perde: o que sai de uma face entra na outra -/
104691  
104692  /-- ★★ **AS DUAS FACES ESGOTAM A IDENTIDADE.** `cos²θ + sin²θ = 1` para todo `θ`: o que se
104693      esvazia na face original **reaparece integralmente na oposta**.
104694  
104695      *O zero aparece numa face sem que a identidade total se perca.* -/
104696  theorem the_two_faces_exhaust_the_identity (θ : ℝ) :
104697      Real.cos θ ^ 2 + Real.sin θ ^ 2 = 1 := by
104698    rw [add_comm]
104699    exact Real.sin_sq_add_cos_sq θ
104700  
104701  /-- ★★ **NO ÂNGULO RETO A TRANSFERÊNCIA É TOTAL:** a face original vai a zero e a oposta vai a
104702      um — e a soma continua sendo um. -/
104703  theorem the_transfer_is_total :
104704      Real.cos (Real.pi / 2) ^ 2 = 0 ∧ Real.sin (Real.pi / 2) ^ 2 = 1 := by
104705    constructor
104706    · rw [Real.cos_pi_div_two]; ring
104707    · rw [Real.sin_pi_div_two]; ring
104708  
104709  /-! ### O fecho -/
104710  
104711  /-- ★★ **O ESVAZIAMENTO, FECHADO:** no ângulo reto o funcional atinge o piso, o piso é
104712      **estritamente positivo**, a forma é **exatamente quadrática** na coordenada centrada, e a
104713      identidade das duas faces **continua valendo um**. Os quatro no mesmo ponto. -/
104714  theorem the_emptying_closes (m k : ℝ) (hm : 0 < m) (hk : 0 ≤ k) :
104715      acFunctional m k (Real.pi / 2) = m
104716      ∧ (∀ θ : ℝ, 0 < acFunctional m k θ)
104717      ∧ (∀ δ : ℝ, acFunctional m k (Real.pi / 2 + δ) = m + k * Real.sin δ ^ 2)
104718      ∧ (∀ θ : ℝ, Real.cos θ ^ 2 + Real.sin θ ^ 2 = 1) :=
104719    ⟨(the_floor_is_attained_at_the_right_angle m k hk).1,
104720     emptying_is_not_annihilation m k hm hk,
104721     the_quadratic_region_is_exact m k,
104722     the_two_faces_exhaust_the_identity⟩
104723  
104724  end
104725  
104726  end TGLExt
104727  ''',
104728      "TGLExt/TheLightInterface.lean":
104729  r'''import TGLExt.TheAngleIsTheProjection
104730  
104731  set_option autoImplicit false
104732  set_option linter.unusedSectionVars false
104733  set_option maxHeartbeats 800000
104734  
104735  /-!
104736  # A INTERFACE DA LUZ — a escada fatora as faces; o quadrado da luz é o gráviton
104737    [BANCADA — 24/08/2026 · P1 + P1b do PLANO DA PROVA FINAL]
104738  
104739  ## A cunhagem do operador
104740  
104741  > *"**GRÁVITON = GERADOR DA LUZ** … agora é a luz que deriva da partícula fundamental da
104742  > gravidade, gerando a geometria em consequência disso."*
104743  > *"**LUZ = interface do gráviton em 3D.**"*
104744  
104745  ## O que se mede antes de se provar (numpy, 24/08)
104746  
104747  `ε_± ⊗ ε_± = (h₊ ± i·h×)/2` a resíduo `2,2e−16`; sob rotação do plano transversal o vetor ganha
104748  fase `e^{iθ}` e o tensor ganha `e^{2iθ}` — resíduo máximo `2,5e−16` em 200 ângulos. **O ângulo
104749  DOBRA do vetor para o tensor; a interface toma a raiz do ângulo.**
104750  
104751  ## ⚠ A DELIMITAÇÃO, antes de qualquer prova
104752  
104753  * **NÃO se constrói aqui o fóton físico** — não há campo de Maxwell, não há calibre `U(1)`, não
104754    há dinâmica. `lightPlus`/`lightMinus` são os **vetores de peso 1** do gerador transversal; a
104755    identificação com a polarização do fóton é **[KNOWN] em QFT** (os tensores TT do gráviton são
104756    quadrados dos vetores de polarização do fóton) e **[ONTO]** na leitura do operador.
104757  * `genK` é o gerador da rotação transversal (`SO(2)`), **não** o `J` modular antilinear — o
104758    kernel expressamente não estende (`TheRecordOfJ`).
104759  * A leitura em regimes de potências de `c` (`c⁰ → c¹ → c² → c³`) é **[CONJ/ONTO]** e **não
104760    aparece em enunciado nenhum** desta pedra.
104761  * β jamais entra no Lean. Sem sorry, sem axiom. **Nada aqui move o gate.**
104762  
104763  ## ★★★ OS TEOREMAS
104764  
104765  **ATO I — A ESCADA (P1):** com `h_± := h₊ ± i·h×` (raízes de peso `±2i` do gerador):
104766  
104767      genK·h_± − h_±·genK = ±2i·h_±        (o peso 2 — o spin 2 legível como número)
104768      h_±² = 0                              (cada raiz é nilpotente)
104769      h₊·h₋ = 4·P₊   e   h₋·h₊ = 4·P₋      (★ A ESCADA FATORA AS PROJEÇÕES do gerador)
104770  
104771  *Liga `GravitonPolarization` (as polarizações) a `TheAngleIsTheProjection` (as faces `P±`) —
104772  duas pedras até hoje desligadas.*
104773  
104774  **ATO II — A INTERFACE (P1b):** com `ε_± := (1, ±i)` (os vetores da luz):
104775  
104776      ε_± ⊗ ε_± = h_±                       (★ O QUADRADO DA LUZ É O GRÁVITON)
104777      genK·ε_± = ±i·ε_±                     (o gerador lê a luz a peso 1 — a METADE)
104778      𝒪_θ·ε₊ = e^{iθ}·ε₊                   (a interface carrega o ângulo…)
104779      𝒪_θ·h₊·𝒪_θᵀ = (e^{iθ})²·h₊          (…e o tensor carrega o QUADRADO do ângulo)
104780  
104781  > **A luz é a interface: o objeto vetorial (3D-legível) cujo quadrado é o tensor do gráviton,
104782  > e cuja fase é a raiz da fase dele.** A equação publicada `g = √|L|` sobrevive intacta —
104783  > só a seta de leitura inverte (a luz como raiz do gráviton, o gráviton como quadrado da luz).
104784  
104785  ## O que fica provado e o que não
104786  
104787  **PROVA-SE:** a fatoração da escada pelas projeções; a fatoração do tensor pelo vetor; os pesos
104788  `1` e `2` do mesmo gerador (a duplicação do ângulo como teorema, infinitesimal e finito).
104789  **NÃO SE PROVA:** que o fóton físico exista, que a luz "venha" do gráviton na natureza, ou
104790  qualquer dinâmica. É a face algébrica da tipagem — exata, e só ela.
104791  -/
104792  
104793  namespace TGLExt
104794  
104795  open Matrix Complex
104796  
104797  noncomputable section
104798  
104799  /-- a polarização `+` do gráviton, sobre ℂ (o lift de `polPlus`). -/
104800  def hPlusC : Matrix (Fin 2) (Fin 2) ℂ := !![1, 0; 0, -1]
104801  
104802  /-- a polarização `×` do gráviton, sobre ℂ (o lift de `polCross`). -/
104803  def hCrossC : Matrix (Fin 2) (Fin 2) ℂ := !![0, 1; 1, 0]
104804  
104805  /-- a raiz de peso `+2i`: `h₊ + i·h×`. -/
104806  def rootPlus : Matrix (Fin 2) (Fin 2) ℂ := hPlusC + Complex.I • hCrossC
104807  
104808  /-- a raiz de peso `−2i`: `h₊ − i·h×`. -/
104809  def rootMinus : Matrix (Fin 2) (Fin 2) ℂ := hPlusC - Complex.I • hCrossC
104810  
104811  /-- a luz `+`: o vetor `(1, i)` do plano transversal. -/
104812  def lightPlus : Fin 2 → ℂ := ![1, Complex.I]
104813  
104814  /-- a luz `−`: o vetor `(1, −i)`. -/
104815  def lightMinus : Fin 2 → ℂ := ![1, -Complex.I]
104816  
104817  /-- tática desta pedra, face matricial: conta entrada a entrada em `Fin 2`, `I² = −1` à mão. -/
104818  macro "faces" : tactic =>
104819    `(tactic| (ext i j; fin_cases i <;> fin_cases j <;>
104820        simp [hPlusC, hCrossC, rootPlus, rootMinus, lightPlus, lightMinus, genK, projPlus,
104821              projMinus, angFamily, Matrix.mul_apply, Fin.sum_univ_two, Matrix.one_apply,
104822              Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, Matrix.zero_apply,
104823              Matrix.transpose_apply, Matrix.vecMulVec, Matrix.of_apply,
104824              Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons, Fin.isValue,
104825              pow_two, Complex.ext_iff, Complex.I_re, Complex.I_im] <;>
104826        (repeat' constructor) <;> (first | ring | trivial)))
104827  
104828  /-- tática desta pedra, face vetorial. -/
104829  macro "feixe" : tactic =>
104830    `(tactic| (funext i; fin_cases i <;>
104831        simp [hPlusC, hCrossC, rootPlus, rootMinus, lightPlus, lightMinus, genK, angFamily,
104832              Matrix.mulVec, dotProduct, Fin.sum_univ_two, Matrix.one_apply, Matrix.add_apply,
104833              Matrix.sub_apply, Matrix.smul_apply, Matrix.cons_val_zero, Matrix.cons_val_one,
104834              Matrix.head_cons, Fin.isValue, Pi.smul_apply, smul_eq_mul,
104835              Complex.ext_iff, Complex.I_re, Complex.I_im] <;>
104836        (repeat' constructor) <;> (first | ring | trivial)))
104837  
104838  /-! ### ATO I — A ESCADA (P1) -/
104839  
104840  /-- ★★ **AS DUAS RAÍZES SÃO AS DUAS POLARIZAÇÕES**, sem resto:
104841      `h₊ = (root₊ + root₋)/2` e `h× = (root₊ − root₋)/2i` — aqui na forma sem divisão. -/
104842  theorem the_two_roots_are_the_two_polarizations :
104843      rootPlus + rootMinus = (2 : ℂ) • hPlusC
104844      ∧ rootPlus - rootMinus = (2 * Complex.I) • hCrossC := by
104845    constructor <;> faces
104846  
104847  /-- ★★★ **OS PESOS SÃO `±2i` — o spin 2 legível como número.**
104848      `[genK, root₊] = +2i·root₊` e `[genK, root₋] = −2i·root₋`. *É a forma infinitesimal do
104849      `e^{±2iθ}` que `GravitonPolarization` prova na forma finita.* -/
104850  theorem the_ladder_weights_are_plus_minus_two :
104851      genK * rootPlus - rootPlus * genK = (2 * Complex.I) • rootPlus
104852      ∧ genK * rootMinus - rootMinus * genK = (-(2 * Complex.I)) • rootMinus := by
104853    constructor <;> faces
104854  
104855  /-- ★★ **CADA RAIZ É NILPOTENTE:** `root_±² = 0`. *Subir duas vezes não há para onde: o setor
104856      tem exatamente dois pesos.* -/
104857  theorem the_roots_are_nilpotent :
104858      rootPlus * rootPlus = 0 ∧ rootMinus * rootMinus = 0 := by
104859    constructor <;> faces
104860  
104861  /-- ★★★ **A ESCADA FATORA AS PROJEÇÕES.**
104862  
104863      `root₊ · root₋ = 4·P₊`   e   `root₋ · root₊ = 4·P₋`
104864  
104865      As faces espectrais do gerador (`TheAngleIsTheProjection`) **fatoram-se pelas polarizações
104866      do gráviton** — as duas pedras eram uma. -/
104867  theorem the_ladder_factors_the_projections :
104868      rootPlus * rootMinus = (4 : ℂ) • projPlus
104869      ∧ rootMinus * rootPlus = (4 : ℂ) • projMinus := by
104870    constructor <;> faces
104871  
104872  /-! ### ATO II — A INTERFACE (P1b) -/
104873  
104874  /-- ★★★ **O QUADRADO DA LUZ É O GRÁVITON.**
104875  
104876      `ε_± ⊗ ε_± = root_±`
104877  
104878      O tensor de polarização do gráviton **fatora como o quadrado do vetor da luz** — sem
104879      normalização escondida, igualdade exata de matrizes. -/
104880  theorem the_light_squares_to_the_graviton :
104881      Matrix.vecMulVec lightPlus lightPlus = rootPlus
104882      ∧ Matrix.vecMulVec lightMinus lightMinus = rootMinus := by
104883    constructor <;> faces
104884  
104885  /-- ★★★ **O GERADOR LÊ A LUZ A PESO 1 — a metade do peso do gráviton.**
104886      `genK·ε_± = ±i·ε_±`. *O vetor carrega peso 1; o seu quadrado (o gráviton) carrega peso 2:
104887      a duplicação do ângulo é teorema.* -/
104888  theorem the_generator_reads_the_light_at_half_weight :
104889      genK.mulVec lightPlus = Complex.I • lightPlus
104890      ∧ genK.mulVec lightMinus = (-Complex.I) • lightMinus := by
104891    constructor <;> feixe
104892  
104893  /-- ★★ **A INTERFACE CARREGA O ÂNGULO** (forma finita, vetorial):
104894      `𝒪_θ · ε₊ = e^{iθ} · ε₊`. -/
104895  theorem the_interface_reads_the_angle (θ : ℝ) :
104896      (angFamily θ).mulVec lightPlus = Complex.exp (θ * Complex.I) • lightPlus := by
104897    have hp : Complex.exp ((θ : ℂ) * Complex.I)
104898        = (Real.cos θ : ℂ) + (Real.sin θ : ℂ) * Complex.I := by
104899      rw [Complex.exp_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin]
104900    rw [hp]
104901    feixe
104902  
104903  /-- ★★★ **O TENSOR CARREGA O QUADRADO DO ÂNGULO** (forma finita, tensorial):
104904  
104905      `𝒪_θ · root₊ · 𝒪_θᵀ = (e^{iθ})² · root₊`
104906  
104907      *A fase do gráviton é o QUADRADO da fase da luz — a equação publicada `g = √|L|` lida na
104908      direção inversa: a luz é a raiz.* -/
104909  theorem the_tensor_squares_the_phase (θ : ℝ) :
104910      angFamily θ * rootPlus * (angFamily θ).transpose
104911        = (Complex.exp (θ * Complex.I)) ^ 2 • rootPlus := by
104912    have hp : Complex.exp ((θ : ℂ) * Complex.I)
104913        = (Real.cos θ : ℂ) + (Real.sin θ : ℂ) * Complex.I := by
104914      rw [Complex.exp_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin]
104915    rw [hp]
104916    faces
104917  
104918  /-- ★ o fecho, num enunciado: **a luz é a interface do gráviton** — o quadrado do vetor é o
104919      tensor, o gerador lê o vetor à metade do peso com que lê o tensor. -/
104920  theorem the_light_is_the_interface_of_the_graviton :
104921      Matrix.vecMulVec lightPlus lightPlus = rootPlus
104922      ∧ genK.mulVec lightPlus = Complex.I • lightPlus
104923      ∧ genK * rootPlus - rootPlus * genK = (2 * Complex.I) • rootPlus :=
104924    ⟨the_light_squares_to_the_graviton.1,
104925     the_generator_reads_the_light_at_half_weight.1,
104926     the_ladder_weights_are_plus_minus_two.1⟩
104927  
104928  end
104929  
104930  end TGLExt
104931  ''',
104932      "TGLExt/FrontierCertificate.lean":
104933  r'''import TGLExt.WedgeNet
104934  
104935  set_option autoImplicit false
104936  set_option linter.unusedSectionVars false
104937  set_option maxHeartbeats 400000
104938  
104939  /-!
104940  # O CERTIFICADO DA FRONTEIRA — o contrato que os nomes reservados terão de habitar
104941    [BANCADA — 24/08/2026 · fecha o buraco de contrato da v200]
104942  
104943  ## POR QUÊ esta pedra existe
104944  
````
