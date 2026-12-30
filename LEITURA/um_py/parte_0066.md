<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 66 de 542 · reading edition, part 66 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 84.699 a 86.214 do um.py; bytes [5351838, 5421225) da fonte (o original exato desta faixa: `curl -L -r 5351838-5421224 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0065.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0067.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0066.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 84699  /-! ## E4 — holonomia do triângulo -/
 84700  
 84701  /-- [KERNEL] HOLONOMIA TRIVIAL DO TRIÂNGULO:
 84702      `[Dφ:Dψ]_t · [Dψ:Dχ]_t · [Dχ:Dφ]_t = 1` — o transporte modular ao
 84703      longo de um circuito fechado de estados retorna à identidade. -/
 84704  theorem cocycle_triangle (t : ℝ) :
 84705      cocycle phi psi t * cocycle psi chi t * cocycle chi phi t = 1 := by
 84706    rw [cocycle_chain, cocycle_chain, cocycle_self]
 84707  
 84708  /-! ## E2 — identidade temporal σ-torcida (a lei estrutural) -/
 84709  
 84710  /-- [KERNEL] IDENTIDADE DE COCICLO: `u_{s+t} = u_s · σ^ψ_s(u_t)` — a
 84711      composição temporal é TORCIDA pelo fluxo modular do estado de
 84712      referência: é isto que faz de `u_t` um cociclo (e não um mero grupo
 84713      a um parâmetro). Verificação:
 84714      `u_s·σ^ψ_s(u_t) = φ^{is}ψ^{-is}·ψ^{is}φ^{it}ψ^{-it}·ψ^{-is}
 84715      = φ^{i(s+t)}ψ^{-i(s+t)}`. -/
 84716  theorem cocycle_temporal (s t : ℝ) :
 84717      cocycle phi psi (s + t)
 84718        = cocycle phi psi s * sigma psi s (cocycle phi psi t) := by
 84719    simp only [cocycle, sigma]
 84720    calc modPow phi (s + t) * modPow psi (-(s + t))
 84721        = modPow phi s * modPow phi t * (modPow psi (-t) * modPow psi (-s)) := by
 84722          rw [modPow_add, neg_add_rev, modPow_add]
 84723      _ = modPow phi s * ((modPow psi (-s) * modPow psi s) *
 84724            (modPow phi t * (modPow psi (-t) * modPow psi (-s)))) := by
 84725          rw [modPow_neg_mul, one_mul]
 84726          simp only [mul_assoc]
 84727      _ = modPow phi s * modPow psi (-s) *
 84728            (modPow psi s * (modPow phi t * modPow psi (-t)) * modPow psi (-s)) := by
 84729          simp only [mul_assoc]
 84730  
 84731  /-! ## U — unitariedade -/
 84732  
 84733  /-- [KERNEL] `([Dφ:Dψ]_t)ᴴ = [Dψ:Dφ]_t`: a adjunta INVERTE os estados no
 84734      mesmo t — `(φ^{it}ψ^{-it})ᴴ = ψ^{it}φ^{-it}`. -/
 84735  theorem cocycle_conjTranspose (t : ℝ) :
 84736      (cocycle phi psi t)ᴴ = cocycle psi phi t := by
 84737    simp only [cocycle, conjTranspose_mul, modPow_conjTranspose, neg_neg]
 84738  
 84739  /-- [KERNEL] `[Dφ:Dψ]_t` é UNITÁRIO: produto de unitários do fluxo modular. -/
 84740  theorem cocycle_mem_unitary (t : ℝ) :
 84741      cocycle phi psi t ∈ unitary (Matrix n n ℂ) :=
 84742    mul_mem (modPow_mem_unitary phi t) (modPow_mem_unitary psi (-t))
 84743  
 84744  /-! ## E3c — gerador no caso comutante -/
 84745  
 84746  /-- [KERNEL] GERADOR NO CASO COMUTANTE: se `log φ` e `log ψ` comutam,
 84747      `[Dφ:Dψ]_t = exp(it·(log φ − log ψ))` — o cociclo é gerado pela
 84748      DIFERENÇA dos hamiltonianos modulares (o caso geral exige a expansão
 84749      de Dyson, fora da sombra finita comutante). -/
 84750  theorem cocycle_of_commute (h : Commute (logRho phi) (logRho psi)) (t : ℝ) :
 84751      cocycle phi psi t
 84752        = exp (((t : ℂ) * Complex.I) • (logRho phi - logRho psi)) := by
 84753    have hneg : ((-t : ℝ) : ℂ) * Complex.I = -((t : ℂ) * Complex.I) := by
 84754      push_cast
 84755      ring
 84756    have hcomm : Commute (((t : ℂ) * Complex.I) • logRho phi)
 84757        (-(((t : ℂ) * Complex.I) • logRho psi)) :=
 84758      ((h.smul_left _).smul_right _).neg_right
 84759    simp only [cocycle, modPow]
 84760    rw [hneg, neg_smul, ← Matrix.exp_add_of_commute _ _ hcomm, ← sub_eq_add_neg,
 84761      ← smul_sub]
 84762  
 84763  /-! ## E6 — covariância unitária (a face finita da covariância global) -/
 84764  
 84765  /-- [KERNEL] CONJUGAÇÃO DO GERADOR: `log(VφVᴴ) = V·(log φ)·Vᴴ` para V
 84766      unitário e φ positiva-definida — o cálculo funcional contínuo comuta
 84767      com o automorfismo interno `Unitary.conjStarAlgAut`
 84768      (`StarAlgHomClass.map_cfc`). -/
 84769  theorem logRho_conj (V : Matrix n n ℂ) (hV : V ∈ unitary (Matrix n n ℂ))
 84770      (hphi : phi.PosDef) :
 84771      logRho (V * phi * Vᴴ) = V * logRho phi * Vᴴ := by
 84772    have ha : IsSelfAdjoint phi := hphi.isHermitian.isSelfAdjoint
 84773    have hf : ContinuousOn Real.log (spectrum ℝ phi) :=
 84774      Real.continuousOn_log.mono fun x hx =>
 84775        (hphi.isStrictlyPositive.spectrum_pos hx).ne'
 84776    have hcont : Continuous fun x : Matrix n n ℂ => V * x * star V :=
 84777      (continuous_mul_const (star V)).comp (continuous_const_mul V)
 84778    have hsa : IsSelfAdjoint (V * phi * star V) := ha.conjugate V
 84779    have key := StarAlgHomClass.map_cfc (S := ℂ)
 84780      (Unitary.conjStarAlgAut ℂ (Matrix n n ℂ) ⟨V, hV⟩) Real.log phi hf hcont ha hsa
 84781    simp only [Unitary.conjStarAlgAut_apply] at key
 84782    exact key.symm
 84783  
 84784  /-- [KERNEL] COVARIÂNCIA DO FLUXO: `(VφVᴴ)^{it} = V·φ^{it}·Vᴴ` — conjugar
 84785      o estado conjuga o unitário modular (`Matrix.exp_conj` sobre
 84786      `logRho_conj`). -/
 84787  theorem modPow_conj (V : Matrix n n ℂ) (hV : V ∈ unitary (Matrix n n ℂ))
 84788      (hphi : phi.PosDef) (t : ℝ) :
 84789      modPow (V * phi * Vᴴ) t = V * modPow phi t * Vᴴ := by
 84790    have h1 : Vᴴ * V = 1 := by
 84791      rw [← Matrix.star_eq_conjTranspose]
 84792      exact (Unitary.mem_iff.mp hV).1
 84793    have h2 : V * Vᴴ = 1 := by
 84794      rw [← Matrix.star_eq_conjTranspose]
 84795      exact (Unitary.mem_iff.mp hV).2
 84796    have hVu : IsUnit V := ⟨⟨V, Vᴴ, h2, h1⟩, rfl⟩
 84797    have hVinv : V⁻¹ = Vᴴ := Matrix.inv_eq_left_inv h1
 84798    unfold modPow
 84799    rw [logRho_conj phi V hV hphi, ← smul_mul_assoc, ← mul_smul_comm, ← hVinv]
 84800    exact Matrix.exp_conj _ _ hVu
 84801  
 84802  /-- [KERNEL] COVARIÂNCIA UNITÁRIA DO COCICLO — a face finita da covariância
 84803      global do Lema 3: conjugar os ESTADOS pelo unitário V conjuga o
 84804      COCICLO, `[D(VφVᴴ) : D(VψVᴴ)]_t = V·[Dφ:Dψ]_t·Vᴴ`. O levantamento ao
 84805      cociclo de Connes em III₁ genuína (sem projeções minimais) é o teorema
 84806      aberto — aqui vive só o esqueleto algébrico. -/
 84807  theorem cocycle_covariance (V : Matrix n n ℂ) (hV : V ∈ unitary (Matrix n n ℂ))
 84808      (hphi : phi.PosDef) (hpsi : psi.PosDef) (t : ℝ) :
 84809      cocycle (V * phi * Vᴴ) (V * psi * Vᴴ) t = V * cocycle phi psi t * Vᴴ := by
 84810    have h1 : Vᴴ * V = 1 := by
 84811      rw [← Matrix.star_eq_conjTranspose]
 84812      exact (Unitary.mem_iff.mp hV).1
 84813    simp only [cocycle]
 84814    rw [modPow_conj phi V hV hphi t, modPow_conj psi V hV hpsi (-t)]
 84815    calc V * modPow phi t * Vᴴ * (V * modPow psi (-t) * Vᴴ)
 84816        = V * (modPow phi t * ((Vᴴ * V) * (modPow psi (-t) * Vᴴ))) := by
 84817          simp only [mul_assoc]
 84818      _ = V * (modPow phi t * modPow psi (-t)) * Vᴴ := by
 84819          rw [h1, one_mul]
 84820          simp only [mul_assoc]
 84821  
 84822  end
 84823  
 84824  end TGLExt
 84825  ''',
 84826      "TGLExt/Commutant.lean":
 84827  r'''import Mathlib
 84828  
 84829  set_option autoImplicit false
 84830  
 84831  /-!
 84832  # Comutante: a semente do Degrau 1   [TGLExt -- frente experimental]
 84833  
 84834  O comutante de um conjunto de operadores, com os fatos básicos que a mathlib
 84835  não empacota nesta forma: e' subálgebra unital fechada por estrela (quando o
 84836  conjunto e' fechado por estrela), a antitonia, e a inclusão no bicomutante
 84837  `S ⊆ S′′`. Puramente algébrico -- vale em qualquer anel-* (em particular nas
 84838  álgebras de matrizes e em B(H)). E' o primeiro tijolo do bicomutante finito
 84839  (Degrau 1) e, adiante, do Tomita-Takesaki finito (Degrau 0).
 84840  Sem sorry, sem axiom. Negativo honesto e' resultado.
 84841  -/
 84842  
 84843  namespace TGLExt
 84844  
 84845  variable {A : Type} [Ring A]
 84846  
 84847  /-- O comutante de um conjunto: tudo que comuta com todos os elementos. -/
 84848  def commutantSet (S : Set A) : Set A := {x : A | ∀ s ∈ S, s * x = x * s}
 84849  
 84850  theorem mem_commutantSet {S : Set A} {x : A} :
 84851      x ∈ commutantSet S ↔ ∀ s ∈ S, s * x = x * s := Iff.rfl
 84852  
 84853  /-- [KERNEL] `1` está em todo comutante. -/
 84854  theorem one_mem_commutant (S : Set A) : (1 : A) ∈ commutantSet S :=
 84855    fun s _ => by rw [mul_one, one_mul]
 84856  
 84857  /-- [KERNEL] `0` está em todo comutante. -/
 84858  theorem zero_mem_commutant (S : Set A) : (0 : A) ∈ commutantSet S :=
 84859    fun s _ => by rw [mul_zero, zero_mul]
 84860  
 84861  /-- [KERNEL] O comutante é fechado por soma. -/
 84862  theorem add_mem_commutant {S : Set A} {x y : A}
 84863      (hx : x ∈ commutantSet S) (hy : y ∈ commutantSet S) :
 84864      x + y ∈ commutantSet S :=
 84865    fun s hs => by rw [mul_add, add_mul, hx s hs, hy s hs]
 84866  
 84867  /-- [KERNEL] O comutante é fechado por produto. -/
 84868  theorem mul_mem_commutant {S : Set A} {x y : A}
 84869      (hx : x ∈ commutantSet S) (hy : y ∈ commutantSet S) :
 84870      x * y ∈ commutantSet S := by
 84871    intro s hs
 84872    rw [← mul_assoc, hx s hs, mul_assoc, hy s hs, ← mul_assoc]
 84873  
 84874  /-- [KERNEL] O comutante é fechado por negação. -/
 84875  theorem neg_mem_commutant {S : Set A} {x : A} (hx : x ∈ commutantSet S) :
 84876      -x ∈ commutantSet S :=
 84877    fun s hs => by rw [mul_neg, neg_mul, hx s hs]
 84878  
 84879  /-- [KERNEL] Se `S` é fechado por estrela, o comutante também é
 84880      (o primeiro passo rumo a `S′` como álgebra de von Neumann). -/
 84881  theorem star_mem_commutant [StarRing A] {S : Set A} (hS : ∀ s ∈ S, star s ∈ S)
 84882      {x : A} (hx : x ∈ commutantSet S) :
 84883      star x ∈ commutantSet S := by
 84884    intro s hs
 84885    have h := hx (star s) (hS s hs)
 84886    calc s * star x = star (x * star s) := by rw [star_mul, star_star]
 84887      _ = star (star s * x) := by rw [h]
 84888      _ = star x * s := by rw [star_mul, star_star]
 84889  
 84890  /-- [KERNEL] ANTITONIA: conjunto maior, comutante menor. -/
 84891  theorem commutant_antitone {S T : Set A} (h : S ⊆ T) :
 84892      commutantSet T ⊆ commutantSet S :=
 84893    fun _ hx s hs => hx s (h hs)
 84894  
 84895  /-- [KERNEL] `S ⊆ S′′`: todo elemento comuta com o que comuta com ele.
 84896      O primeiro meio-passo do bicomutante. -/
 84897  theorem subset_bicommutant (S : Set A) :
 84898      S ⊆ commutantSet (commutantSet S) :=
 84899    fun s hs _ hx => (hx s hs).symm
 84900  
 84901  /-- [KERNEL] `S′ = S′′′`: o comutante estabiliza no terceiro passo.
 84902      (Consequência formal de antitonia + `S ⊆ S′′` — o fecho de Galois.) -/
 84903  theorem commutant_triple (S : Set A) :
 84904      commutantSet (commutantSet (commutantSet S)) = commutantSet S := by
 84905    apply Set.Subset.antisymm
 84906    · exact commutant_antitone (subset_bicommutant S)
 84907    · exact subset_bicommutant (commutantSet S)
 84908  
 84909  /-- [KERNEL] Ponte para a mathlib: nosso comutante É `Set.centralizer`, na
 84910      mesma ordem `s * x = x * s`. Auditoria honesta (recon 11/07/2026): os dez
 84911      teoremas acima têm análogos em `Set.*_centralizer`; o que a mathlib NÃO
 84912      tem é o teorema do bicomutante como TEOREMA (em `VonNeumannAlgebra` ele é
 84913      campo estrutural) — essa é a contribuição-alvo desta frente. -/
 84914  theorem commutantSet_eq_centralizer (S : Set A) :
 84915      commutantSet S = Set.centralizer S := rfl
 84916  
 84917  end TGLExt
 84918  ''',
 84919      "TGLExt/CondExpect.lean":
 84920  r'''import TGLExt.LeftRight
 84921  
 84922  set_option autoImplicit false
 84923  
 84924  /-!
 84925  # Tomiyama finito: esperanças condicionais + relação de Jones + MASA
 84926    [TGLExt — Degrau 1 (fecho parcial) → entrada do Degrau 2]
 84927  
 84928  As duas esperanças condicionais canônicas de `Mₙ(ℂ)` como teoremas de kernel:
 84929  
 84930  * `E_ℂ = trExpect` (sobre os escalares): unital, idempotente, preserva o
 84931    traço, autoadjunta na forma de Frobenius — e a RELAÇÃO DE JONES ESCALAR
 84932    `e·L_x·e = (Tr x / n)·e`;
 84933  * `E_D = diagExpect` (sobre a subálgebra diagonal): unital, idempotente,
 84934    D-bimodular, preserva traço, autoadjunta em Frobenius, POSITIVA — e a
 84935    RELAÇÃO DE JONES `e_D·L_x·e_D = L_{E_D(x)}·e_D`: a compressão pelo
 84936    espelho É a esperança condicional (a lei do transporte do seletor, v26
 84937    da casa, agora como teorema externo em dimensão finita);
 84938  * MASA: `D′ = D` — a diagonal é maximal abeliana (o comutante DENTRO da
 84939    álgebra, primeiro uso do `commutantSet` em `Mₙ` em vez de `End`).
 84940  
 84941  β NÃO entra: infraestrutura pura. Sem sorry, sem axiom.
 84942  -/
 84943  
 84944  namespace TGLExt
 84945  
 84946  open Matrix
 84947  open scoped ComplexOrder
 84948  
 84949  noncomputable section
 84950  
 84951  variable {n : Type} [Fintype n] [DecidableEq n]
 84952  
 84953  /-! ## C1: a esperança condicional tracial E_ℂ -/
 84954  
 84955  /-- `E_ℂ(x) = (Tr x / n)·1` — a esperança condicional sobre os escalares. -/
 84956  def trExpect (x : Matrix n n ℂ) : Matrix n n ℂ :=
 84957    (x.trace / (Fintype.card n : ℂ)) • (1 : Matrix n n ℂ)
 84958  
 84959  theorem trExpect_one [Nonempty n] : trExpect (1 : Matrix n n ℂ) = 1 := by
 84960    simp [trExpect]
 84961  
 84962  /-- [KERNEL] `E_ℂ` preserva o traço (traço de Markov). -/
 84963  theorem trace_trExpect [Nonempty n] (x : Matrix n n ℂ) :
 84964      (trExpect x).trace = x.trace := by
 84965    have hc : ((Fintype.card n : ℂ)) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
 84966    simp [trExpect, div_mul_cancel₀ _ hc]
 84967  
 84968  theorem trExpect_idem [Nonempty n] (x : Matrix n n ℂ) :
 84969      trExpect (trExpect x) = trExpect x := by
 84970    rw [show trExpect (trExpect x)
 84971        = ((trExpect x).trace / (Fintype.card n : ℂ)) • (1 : Matrix n n ℂ) from rfl,
 84972      trace_trExpect]
 84973    rfl
 84974  
 84975  /-- [KERNEL] `E_ℂ` é autoadjunta na forma de Frobenius: projeção ORTOGONAL. -/
 84976  theorem frob_trExpect_symm (x y : Matrix n n ℂ) :
 84977      frob (trExpect x) y = frob x (trExpect y) := by
 84978    simp only [frob, trExpect, conjTranspose_smul, conjTranspose_one, Matrix.smul_mul,
 84979      Matrix.one_mul, Matrix.mul_smul, Matrix.mul_one, trace_smul, smul_eq_mul,
 84980      trace_conjTranspose, star_div₀, star_natCast]
 84981    ring
 84982  
 84983  /-! ## C2: eTr como endomorfismo e a relação de Jones escalar -/
 84984  
 84985  /-- `E_ℂ` empacotada como endomorfismo de `H = Mₙ(ℂ)`. -/
 84986  def eTr : Module.End ℂ (Matrix n n ℂ) where
 84987    toFun := trExpect
 84988    map_add' x y := by simp [trExpect, add_div, add_smul]
 84989    map_smul' c x := by simp [trExpect, smul_smul, mul_div_assoc]
 84990  
 84991  @[simp] theorem eTr_apply (x : Matrix n n ℂ) : eTr x = trExpect x := rfl
 84992  
 84993  /-- [KERNEL] RELAÇÃO DE JONES ESCALAR: `e·L_x·e = (Tr x/n)·e` — comprimir
 84994      pelo projetor tracial devolve o peso do estado. -/
 84995  theorem eTr_Lmul_eTr (x : Matrix n n ℂ) :
 84996      eTr * Lmul x * eTr = (x.trace / (Fintype.card n : ℂ)) • eTr := by
 84997    refine LinearMap.ext fun y => ?_
 84998    simp only [Module.End.mul_apply, LinearMap.smul_apply, eTr_apply, Lmul_apply,
 84999      trExpect, Matrix.mul_smul, Matrix.mul_one, trace_smul, smul_eq_mul, smul_smul]
 85000    congr 1
 85001    ring
 85002  
 85003  /-! ## C3: a esperança condicional diagonal E_D -/
 85004  
 85005  /-- `E_D(x) = diag(x)` — a esperança condicional sobre a subálgebra diagonal. -/
 85006  def diagExpect (x : Matrix n n ℂ) : Matrix n n ℂ := diagonal x.diag
 85007  
 85008  omit [Fintype n] in
 85009  theorem diagExpect_one : diagExpect (1 : Matrix n n ℂ) = 1 := by
 85010    simp [diagExpect]
 85011  
 85012  omit [Fintype n] in
 85013  theorem diagExpect_idem (x : Matrix n n ℂ) :
 85014      diagExpect (diagExpect x) = diagExpect x := by
 85015    simp [diagExpect]
 85016  
 85017  omit [Fintype n] in
 85018  theorem diagExpect_diagonal (d : n → ℂ) : diagExpect (diagonal d) = diagonal d := by
 85019    simp [diagExpect]
 85020  
 85021  /-- [KERNEL] `E_D` é D-BIMODULAR: a lei da esperança condicional
 85022      (Tomiyama finito — o dado central de `ConditionalExpectationData` da
 85023      casa, agora teorema externo). -/
 85024  theorem diagExpect_bimod (d d' : n → ℂ) (x : Matrix n n ℂ) :
 85025      diagExpect (diagonal d * x * diagonal d')
 85026        = diagonal d * diagExpect x * diagonal d' := by
 85027    ext i j
 85028    by_cases h : i = j
 85029    · subst h; simp [diagExpect]
 85030    · simp [diagExpect, h]
 85031  
 85032  /-- [KERNEL] `E_D` preserva o traço. -/
 85033  theorem trace_diagExpect (x : Matrix n n ℂ) : (diagExpect x).trace = x.trace := by
 85034    simp [diagExpect, Matrix.trace]
 85035  
 85036  /-- [KERNEL] `E_D` é autoadjunta na forma de Frobenius: projeção ORTOGONAL. -/
 85037  theorem frob_diagExpect_symm (x y : Matrix n n ℂ) :
 85038      frob (diagExpect x) y = frob x (diagExpect y) := by
 85039    simp [frob, diagExpect, Matrix.trace, Matrix.mul_apply, diagonal_apply,
 85040      conjTranspose_apply, Finset.sum_ite_eq, apply_ite]
 85041  
 85042  omit [Fintype n] in
 85043  /-- [KERNEL] `E_D` é POSITIVA: leva psd em psd (esperança condicional genuína). -/
 85044  theorem diagExpect_posSemidef {x : Matrix n n ℂ} (hx : x.PosSemidef) :
 85045      (diagExpect x).PosSemidef :=
 85046    posSemidef_diagonal_iff.mpr fun _ => hx.diag_nonneg
 85047  
 85048  /-! ## C4: eD como endomorfismo e a relação de Jones -/
 85049  
 85050  /-- `E_D` empacotada como endomorfismo de `H = Mₙ(ℂ)` (o projetor de Jones
 85051      da inclusão `D ⊆ Mₙ` agindo no GNS do traço). -/
 85052  def eD : Module.End ℂ (Matrix n n ℂ) where
 85053    toFun := diagExpect
 85054    map_add' x y := by simp [diagExpect]
 85055    map_smul' c x := by simp [diagExpect]
 85056  
 85057  omit [Fintype n] in
 85058  @[simp] theorem eD_apply (x : Matrix n n ℂ) : eD x = diagExpect x := rfl
 85059  
 85060  /-- [KERNEL] A RELAÇÃO DE JONES: `e_D·L_x·e_D = L_{E_D(x)}·e_D` — a
 85061      compressão pelo espelho É a esperança condicional. A lei do transporte
 85062      do seletor (v26 da casa), como teorema de kernel em dimensão finita. -/
 85063  theorem eD_Lmul_eD (x : Matrix n n ℂ) :
 85064      eD * Lmul x * eD = Lmul (diagExpect x) * eD := by
 85065    refine LinearMap.ext fun y => ?_
 85066    simp only [Module.End.mul_apply, eD_apply, Lmul_apply]
 85067    ext i j
 85068    by_cases h : i = j
 85069    · subst h; simp [diagExpect]
 85070    · simp [diagExpect, h]
 85071  
 85072  /-! ## C5: a MASA diagonal -/
 85073  
 85074  /-- [KERNEL] MASA: `D′ = D` — o comutante da subálgebra diagonal DENTRO de
 85075      `Mₙ(ℂ)` é ela mesma (maximal abeliana). A prova mata `x i j` (i≠j)
 85076      testando contra o indicador `diagonal (Pi.single i 1)`. -/
 85077  theorem commutant_range_diagonal :
 85078      commutantSet (Set.range (diagonal : (n → ℂ) → Matrix n n ℂ))
 85079        = Set.range (diagonal : (n → ℂ) → Matrix n n ℂ) := by
 85080    apply Set.Subset.antisymm
 85081    · intro x hx
 85082      refine ⟨x.diag, Matrix.ext fun i j => ?_⟩
 85083      by_cases h : i = j
 85084      · subst h; simp
 85085      · have h1 := Matrix.ext_iff.mpr
 85086          (hx (diagonal (Pi.single i 1)) ⟨Pi.single i 1, rfl⟩) i j
 85087        simp only [diagonal_mul, mul_diagonal, Pi.single_eq_same, one_mul,
 85088          Pi.single_eq_of_ne (Ne.symm h), mul_zero] at h1
 85089        simp [diagonal_apply_ne _ h, h1]
 85090    · rintro _ ⟨d, rfl⟩ _ ⟨d', rfl⟩
 85091      exact (commute_diagonal d' d).eq
 85092  
 85093  end
 85094  
 85095  end TGLExt
 85096  ''',
 85097      "TGLExt/ContinuousModularZero.lean":
 85098  r'''import TGLExt.AbsoluteOne
 85099  
 85100  set_option autoImplicit false
 85101  set_option linter.unusedSectionVars false
 85102  
 85103  /-!
 85104  # O zero modular contínuo: a paridade inversa do Um e a dinâmica (q, α)
 85105    [TGLExt — v59, a Resposta 7 kernelizada + a derivação do operador]
 85106  
 85107  A derivação do operador: "o operador contínuo que anula o Um absoluto é o
 85108  ZERO MODULAR — é na derivada do zero que o contínuo se anula; a paridade
 85109  inversa do Um absoluto é o zero modular, a paridade binária originária;
 85110  são simétricos, o referencial um do outro, que não se fecha em si e abre
 85111  a fronteira". E: a inscrição do Um gera densidade máxima imediata; o par
 85112  (1_abs, 0_mod) paga β_TGL para o sistema não cair a zero absoluto — a
 85113  resistência, com H limitado inferiormente e Lindblad modulando ao atrator.
 85114  A Resposta 7 tipa: 0_mod = modo zero do gerador modular (NÃO o operador
 85115  nulo); JKJ = −K; K_abs = 0; q = tanh(κ/2) ímpar, α = sech(κ/2) par;
 85116  A₀ = d/dκ + q/2 com A₀α = 0; SUSY: H₊ = A₀A₀* com potencial ¼ constante.
 85117  
 85118  O QUE ESTA PEDRA PROVA [KERNEL]:
 85119  
 85120  * ★ `modularGen_omega_zero` — o ZERO MODULAR: K_Ψ Ω_Ψ = 0 (o gerador
 85121    K = R_{logρ} − L_{logρ} = −δ_{logρ} anula o NOME — o modo zero, não o
 85122    operador nulo: K ≠ 0 fora do Um quando há contraste);
 85123  * ★ `J_modularGen_J` — A PARIDADE INVERSA: J K J = −K (a conjugação
 85124    modular É a paridade do gerador);
 85125  * ★ `parity_fixed_eq_zero` — o único ponto fixo de K ↦ −K é K = 0;
 85126  * ★ `absolute_modularGen_zero` — A PARIDADE INVERSA DO UM ABSOLUTO É O
 85127    ZERO MODULAR: K_abs = 0 (Δ_abs central ⟹ o gerador do absoluto anula-se
 85128    em TODO argumento);
 85129  * ★ `absolute_faces_half` + `absolute_contrast_zero` — A PARIDADE BINÁRIA
 85130    ORIGINÁRIA: para toda graduação (Γᴴ=Γ, Γ²=1, TrΓ=0), as duas faces do
 85131    absoluto pesam ½ cada e 0_mod = ½ − ½ (o contraste nulo — a Meia-Nat
 85132    como equilíbrio das paridades);
 85133  * ★ a CARTA ESCALAR (q, α): `one_eq_q_sq_add_alpha_sq` (1 = q² + α² como
 85134    teorema contínuo em κ); `q_odd`/`alpha_even` (as faces ímpar/par);
 85135    `alpha_deriv_zero` ("é na derivada do zero que o contínuo se anula":
 85136    α'(0) = 0 — a face par tem ponto crítico no auto-conjugado);
 85137  * ★ `alpha_transport` — O TRANSPORTE: α' = −(q/2)·α (HasDerivAt genuína)
 85138    — A₀α = 0: q/2 é a conexão escalar, α é a seção paralela do Um;
 85139  * ★ `W_hasDerivAt` + `susy_threshold` + `susy_partner_gap` — a fatoração
 85140    SUSY: W = q/2 tem W' = α²/4, logo **W² + W' = ¼ (o potencial parceiro é
 85141    a constante ¼ — o limiar do contínuo) EXATAMENTE PORQUE 1 = q² + α²**;
 85142    e W² − W' = ¼ − α²/2 (o poço de Pöschl–Teller do modo zero).
 85143  
 85144  HONESTIDADE. O aberto reduzido e nomeado pela Resposta 7:
 85145  `continuousModularDirac_isBreuerFredholm` — afiliação de 𝔻_Ψ ao core
 85146  semifinito, resolvente τ-compacto e 0 < τ(1_{0}(𝔻_Ψ)) < ∞ — e a solda
 85147  multidimensional (≥ 2 direções para curvatura gravitacional). O preço β
 85148  da resistência (Lindblad ao atrator ρ*) é leitura de RUNTIME (β jamais
 85149  aqui: κ genérico). Sem sorry, sem axiom. Negativo honesto é resultado.
 85150  -/
 85151  
 85152  namespace TGLExt
 85153  
 85154  open Matrix
 85155  open scoped ComplexOrder MatrixOrder
 85156  
 85157  noncomputable section
 85158  
 85159  variable {n : Type} [Fintype n] [DecidableEq n]
 85160  
 85161  /-! ## A — o gerador modular, sua paridade e o zero -/
 85162  
 85163  /-- o gerador modular como superoperador: `K = R_{logρ} − L_{logρ}`
 85164      (= −δ_{logρ}; a face finita de `K_Ψ = −log Δ_Ψ`). -/
 85165  def modularGen (ρ : Matrix n n ℂ) (y : Matrix n n ℂ) : Matrix n n ℂ :=
 85166    y * logRho ρ - logRho ρ * y
 85167  
 85168  /-- [KERNEL] o gerador é a excitação do log com sinal trocado:
 85169      `K = −δ_{logρ}` (a ponte com v48/v54: transporte infinitesimal). -/
 85170  theorem modularGen_eq_neg_excite (ρ y : Matrix n n ℂ) :
 85171      modularGen ρ y = - excite (logRho ρ) y := by
 85172    unfold modularGen excite
 85173    rw [neg_sub]
 85174  
 85175  /-- [KERNEL] ★ O ZERO MODULAR: `K_Ψ Ω_Ψ = 0` — o gerador anula o NOME
 85176      (o modo zero do gerador modular, NÃO o operador nulo). -/
 85177  theorem modularGen_omega_zero (ρ : Matrix n n ℂ) (hρ : ρ.PosDef) :
 85178      modularGen ρ (Omega ρ) = 0 := by
 85179    have hc : Commute ρ (Omega ρ) := rho_comm_omega ρ hρ
 85180    have hl : Commute (logRho ρ) (Omega ρ) := hc.cfc_real Real.log
 85181    unfold modularGen
 85182    rw [← hl.eq, sub_self]
 85183  
 85184  /-- [KERNEL] ★ A PARIDADE INVERSA: `J K J = −K` — a conjugação modular
 85185      inverte o gerador (a forma rigorosa de "a paridade inversa"). -/
 85186  theorem J_modularGen_J (ρ : Matrix n n ℂ) (y : Matrix n n ℂ) :
 85187      Jconj (modularGen ρ (Jconj y)) = - modularGen ρ y := by
 85188    unfold modularGen Jconj
 85189    rw [conjTranspose_sub, conjTranspose_mul, conjTranspose_mul,
 85190      conjTranspose_conjTranspose, logRho_conjTranspose, neg_sub]
 85191  
 85192  /-- [KERNEL] ★ o único ponto fixo da paridade `K ↦ −K` é o zero. -/
 85193  theorem parity_fixed_eq_zero {y : Matrix n n ℂ} (h : y = -y) : y = 0 := by
 85194    have h2 : (2 : ℂ) • y = 0 := by
 85195      rw [two_smul]
 85196      exact add_eq_zero_iff_neg_eq.mpr h.symm
 85197    rcases smul_eq_zero.mp h2 with h0 | h0
 85198    · exact absurd h0 two_ne_zero
 85199    · exact h0
 85200  
 85201  /-- [KERNEL] ★ A PARIDADE INVERSA DO UM ABSOLUTO É O ZERO MODULAR:
 85202      `K_abs = 0` — o gerador do absoluto anula-se em todo argumento
 85203      (Δ_abs central; o par simétrico originário (1_abs, 0_mod)). -/
 85204  theorem absolute_modularGen_zero [Nonempty n] (y : Matrix n n ℂ) :
 85205      modularGen (absoluteRho n) y = 0 := by
 85206    have hl : Commute (logRho (absoluteRho n)) y :=
 85207      (absoluteRho_commute y).cfc_real Real.log
 85208    unfold modularGen
 85209    rw [hl.eq, sub_self]
 85210  
 85211  /-! ## B — a paridade binária originária: 0_mod = ½ − ½ -/
 85212  
 85213  /-- [KERNEL] ★ AS DUAS FACES DO ABSOLUTO PESAM ½ CADA: para toda graduação
 85214      de paridade (`Tr Γ = 0`), `ω_abs(P₊) = ω_abs(P₋) = ½` — a Meia-Nat
 85215      como equilíbrio das paridades originárias. -/
 85216  theorem absolute_faces_half [Nonempty n] {Γ : Matrix n n ℂ}
 85217      (hΓ : Γ.trace = 0) :
 85218      gibbs (absoluteRho n) ((2 : ℂ)⁻¹ • (1 + Γ)) = 1 / 2 ∧
 85219      gibbs (absoluteRho n) ((2 : ℂ)⁻¹ • (1 - Γ)) = 1 / 2 := by
 85220    have hn : (Fintype.card n : ℂ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
 85221    constructor
 85222    · rw [gibbs, absoluteRho, ← Matrix.smul_one_eq_diagonal, Matrix.smul_mul,
 85223        Matrix.one_mul, Matrix.trace_smul, Matrix.trace_smul,
 85224        Matrix.trace_add, Matrix.trace_one, hΓ]
 85225      simp only [smul_eq_mul, add_zero]
 85226      field_simp
 85227    · rw [gibbs, absoluteRho, ← Matrix.smul_one_eq_diagonal, Matrix.smul_mul,
 85228        Matrix.one_mul, Matrix.trace_smul, Matrix.trace_smul,
 85229        Matrix.trace_sub, Matrix.trace_one, hΓ]
 85230      simp only [smul_eq_mul, sub_zero]
 85231      field_simp
 85232  
 85233  /-- [KERNEL] ★ 0_mod = ½ − ½: o contraste do absoluto é NULO — o zero
 85234      modular é a diferença nula entre as duas faces originárias do Um. -/
 85235  theorem absolute_contrast_zero [Nonempty n] {Γ : Matrix n n ℂ}
 85236      (hΓ : Γ.trace = 0) :
 85237      gibbs (absoluteRho n) ((2 : ℂ)⁻¹ • (1 - Γ))
 85238        - gibbs (absoluteRho n) ((2 : ℂ)⁻¹ • (1 + Γ)) = 0 := by
 85239    rw [(absolute_faces_half hΓ).1, (absolute_faces_half hΓ).2, sub_self]
 85240  
 85241  end
 85242  
 85243  /-! ## C — a carta escalar (q, α): a correspondência como teorema contínuo -/
 85244  
 85245  noncomputable section
 85246  
 85247  /-- o contraste ímpar: `q(κ) = tanh(κ/2)`. -/
 85248  def qKappa (κ : ℝ) : ℝ := Real.tanh (κ / 2)
 85249  
 85250  /-- a transmissão par: `α(κ) = sech(κ/2)`. -/
 85251  def alphaKappa (κ : ℝ) : ℝ := (Real.cosh (κ / 2))⁻¹
 85252  
 85253  /-- [KERNEL] ★ A CORRESPONDÊNCIA COMO TEOREMA CONTÍNUO: `1 = q² + α²`
 85254      em toda profundidade modular κ — a decomposição pitagórica da
 85255      inscrição do Um (contraste ímpar + transmissão par). -/
 85256  theorem one_eq_q_sq_add_alpha_sq (κ : ℝ) :
 85257      qKappa κ ^ 2 + alphaKappa κ ^ 2 = 1 := by
 85258    unfold qKappa alphaKappa
 85259    have hc : Real.cosh (κ / 2) ≠ 0 := ne_of_gt (Real.cosh_pos _)
 85260    rw [Real.tanh_eq_sinh_div_cosh]
 85261    field_simp
 85262    linarith [Real.cosh_sq (κ / 2)]
 85263  
 85264  /-- [KERNEL] ★ q é a face ÍMPAR da paridade binária. -/
 85265  theorem q_odd (κ : ℝ) : qKappa (-κ) = - qKappa κ := by
 85266    unfold qKappa
 85267    rw [neg_div, Real.tanh_neg]
 85268  
 85269  /-- [KERNEL] ★ α é a face PAR da paridade binária. -/
 85270  theorem alpha_even (κ : ℝ) : alphaKappa (-κ) = alphaKappa κ := by
 85271    unfold alphaKappa
 85272    rw [neg_div, Real.cosh_neg]
 85273  
 85274  @[simp] theorem q_zero : qKappa 0 = 0 := by
 85275    simp [qKappa, Real.tanh_zero]
 85276  
 85277  @[simp] theorem alpha_zero : alphaKappa 0 = 1 := by
 85278    simp [alphaKappa, Real.cosh_zero]
 85279  
 85280  /-- a derivada de `cosh(κ/2)`: `sinh(κ/2)/2`. -/
 85281  theorem cosh_half_hasDerivAt (κ : ℝ) :
 85282      HasDerivAt (fun u : ℝ => Real.cosh (u / 2)) (Real.sinh (κ / 2) / 2) κ := by
 85283    have hg : HasDerivAt (fun u : ℝ => u / 2) (1 / 2) κ := by
 85284      simpa using (hasDerivAt_id κ).div_const 2
 85285    have h0 := (Real.hasDerivAt_cosh (κ / 2)).comp κ hg
 85286    have h : HasDerivAt (fun u : ℝ => Real.cosh (u / 2))
 85287        (Real.sinh (κ / 2) * (1 / 2)) κ := h0
 85288    simpa [div_eq_mul_inv, one_div] using h
 85289  
 85290  /-- a derivada de `sinh(κ/2)`: `cosh(κ/2)/2`. -/
 85291  theorem sinh_half_hasDerivAt (κ : ℝ) :
 85292      HasDerivAt (fun u : ℝ => Real.sinh (u / 2)) (Real.cosh (κ / 2) / 2) κ := by
 85293    have hg : HasDerivAt (fun u : ℝ => u / 2) (1 / 2) κ := by
 85294      simpa using (hasDerivAt_id κ).div_const 2
 85295    have h0 := (Real.hasDerivAt_sinh (κ / 2)).comp κ hg
 85296    have h : HasDerivAt (fun u : ℝ => Real.sinh (u / 2))
 85297        (Real.cosh (κ / 2) * (1 / 2)) κ := h0
 85298    simpa [div_eq_mul_inv, one_div] using h
 85299  
 85300  /-- [KERNEL] ★ O TRANSPORTE DO UM: `α' = −(q/2)·α` (derivada genuína) —
 85301      `A₀ α = 0` com `A₀ = d/dκ + q/2`: q/2 é a CONEXÃO escalar do
 85302      transporte e α é a SEÇÃO PARALELA (o Um transportado à profundidade
 85303      modular κ). -/
 85304  theorem alpha_transport (κ : ℝ) :
 85305      HasDerivAt alphaKappa (-(qKappa κ / 2) * alphaKappa κ) κ := by
 85306    have hc : Real.cosh (κ / 2) ≠ 0 := ne_of_gt (Real.cosh_pos _)
 85307    have h := (cosh_half_hasDerivAt κ).inv hc
 85308    have hval : -(Real.sinh (κ / 2) / 2) / Real.cosh (κ / 2) ^ 2
 85309        = -(qKappa κ / 2) * alphaKappa κ := by
 85310      unfold qKappa alphaKappa
 85311      rw [Real.tanh_eq_sinh_div_cosh]
 85312      field_simp
 85313    rw [hval] at h
 85314    exact h
 85315  
 85316  /-- [KERNEL] ★ "É NA DERIVADA DO ZERO QUE O CONTÍNUO SE ANULA":
 85317      `α'(0) = 0` — a face par tem ponto crítico exato no auto-conjugado
 85318      (o zero modular é o equilíbrio, não a ausência). -/
 85319  theorem alpha_deriv_zero : HasDerivAt alphaKappa 0 0 := by
 85320    have h := alpha_transport 0
 85321    simpa using h
 85322  
 85323  /-- [KERNEL] ★ a derivada da conexão: `W' = α²/4` para `W = q/2`. -/
 85324  theorem W_hasDerivAt (κ : ℝ) :
 85325      HasDerivAt (fun u : ℝ => qKappa u / 2) (alphaKappa κ ^ 2 / 4) κ := by
 85326    have hc : Real.cosh (κ / 2) ≠ 0 := ne_of_gt (Real.cosh_pos _)
 85327    have hq := (sinh_half_hasDerivAt κ).div (cosh_half_hasDerivAt κ) hc
 85328    have hfun : (fun u : ℝ => qKappa u / 2)
 85329        = fun u : ℝ => Real.sinh (u / 2) / Real.cosh (u / 2) / 2 := by
 85330      funext u
 85331      rw [qKappa, Real.tanh_eq_sinh_div_cosh]
 85332    rw [hfun]
 85333    have h2 := hq.div_const 2
 85334    have hid : Real.cosh (κ / 2) ^ 2 - Real.sinh (κ / 2) ^ 2 = 1 := by
 85335      linarith [Real.cosh_sq (κ / 2)]
 85336    have hval : (Real.cosh (κ / 2) / 2 * Real.cosh (κ / 2)
 85337        - Real.sinh (κ / 2) * (Real.sinh (κ / 2) / 2)) / Real.cosh (κ / 2) ^ 2 / 2
 85338        = alphaKappa κ ^ 2 / 4 := by
 85339      unfold alphaKappa
 85340      field_simp
 85341      nlinarith [hid]
 85342    rw [hval] at h2
 85343    exact h2
 85344  
 85345  /-- [KERNEL] ★ O LIMIAR SUSY É A CORRESPONDÊNCIA: `W² + W' = ¼` — o
 85346      potencial parceiro é a CONSTANTE ¼ (onde o contínuo começa)
 85347      EXATAMENTE PORQUE `1 = q² + α²` (dividida por 4). -/
 85348  theorem susy_threshold (κ : ℝ) :
 85349      (qKappa κ / 2) ^ 2 + alphaKappa κ ^ 2 / 4 = 1 / 4 := by
 85350    have h := one_eq_q_sq_add_alpha_sq κ
 85351    nlinarith [h]
 85352  
 85353  /-- [KERNEL] ★ o poço do modo zero: `W² − W' = ¼ − α²/2` — o potencial de
 85354      Pöschl–Teller cujo modo zero normalizável é o próprio α (a fatoração
 85355      supersimétrica da Palavra: H₋ = A₀*A₀ ≥ 0 com H₋α = 0). -/
 85356  theorem susy_partner_gap (κ : ℝ) :
 85357      (qKappa κ / 2) ^ 2 - alphaKappa κ ^ 2 / 4
 85358        = 1 / 4 - alphaKappa κ ^ 2 / 2 := by
 85359    have h := one_eq_q_sq_add_alpha_sq κ
 85360    nlinarith [h]
 85361  
 85362  end
 85363  
 85364  end TGLExt
 85365  ''',
 85366      "TGLExt/CornerFamily.lean":
 85367  r'''import TGLExt.FiniteCrossedProduct
 85368  import TGLExt.GlobalLiftLadder
 85369  
 85370  set_option autoImplicit false
 85371  set_option linter.unusedSectionVars false
 85372  
 85373  /-!
 85374  # A FAMÍLIA DO CANTO: localização, isotonia, covariância, traço finito e
 85375    invariância modular — construída   [TGLExt — v46]
 85376  
 85377  O teorema-alvo do gate do operador ("construir P_F local covariante com
 85378  0 < τ(P_F) < ∞ e [P_F, λ(s)] = 0"), na sua face KERNELIZÁVEL HOJE — com a
 85379  adjudicação da casa (FECHAMENTO_MATRIZ_S_CORE_II.md, 05/07/2026): a
 85380  EXISTÊNCIA de P com τ(P)=1 em II∞ é [REAL clássico]; a CANONICIDADE de
 85381  P_ℱ = s(ker H₃L) é classe unitária [REAL]; τ(P_ℱ)=1 é ω(I)=1 em forma
 85382  tracial [POSTULATE por design]. O que este arquivo PROVA [KERNEL]:
 85383  
 85384  * ★ `corner_fixed_by_flow`: TODO canto espectral `cfc f H` de um `H` que
 85385    comuta com o estado é FIXO pelo fluxo modular — `[P_F, λ(s)] = 0` sai
 85386    DE GRAÇA da construção funcional (P_F = 1_{0}(H₃L) com H₃L função do
 85387    gerador modular ⟹ invariância modular AUTOMÁTICA);
 85388  * ★ `DualScalingData.finite_trace_not_fixed`: τ(m) ≠ 0 ⟹ θ_{s₀}(m) ≠ m —
 85389    o requisito `θ_s(P_F) ≠ P_F` do gate não precisa ser IMPOSTO: é
 85390    TEOREMA (contrapositiva da obstrução v45; o no-go como bússola);
 85391  * ★ a FAMÍLIA DO CANTO CONSTRUÍDA no produto cruzado finito (v44):
 85392    `cornerProj S` para regiões `S ⊆ G`, com TODOS os axiomas de rede:
 85393    - projeção ortogonal (`cornerProj_idem`, `cornerProj_conjTranspose`);
 85394    - LOCALIZAÇÃO/ISOTONIA: `S₁ ⊆ S₂ ⟹ P(S₁)·P(S₂) = P(S₁)` (P(S₁) ≼ P(S₂));
 85395    - COVARIÂNCIA: `λ_g·P(S)·λ_gᴴ = P(g·S)` — o grupo move a região;
 85396    - TRAÇO FINITO: `Tr P(S) = |S|·n` (positivo ⟺ região não-vazia);
 85397    - INVARIÂNCIA MODULAR: `P(S)` comuta com π(A) e com o fluxo dual
 85398      `(πρ)^{it}` — o canto atravessa a dinâmica modular sem deformar.
 85399  
 85400  **HONESTIDADE.** Face finita + tipada. O que NÃO está aqui e segue com
 85401  seu estatuto: a não-trivialidade de `ker H₃L` no core GENUÍNO (III⋊ℝ)
 85402  [CONDITIONAL — falha nomeada `no_zero_lock_kernel`]; a rede AQFT
 85403  contínua de regiões de Minkowski (a testemunha plena); τ(P_ℱ)=1 como
 85404  escolha do Um [POSTULATE]. β JAMAIS entra: ρ, H, f, S genéricos.
 85405  Sem sorry, sem axiom. Negativo honesto é resultado.
 85406  -/
 85407  
 85408  namespace TGLExt
 85409  
 85410  open Matrix NormedSpace
 85411  open scoped ComplexOrder MatrixOrder
 85412  
 85413  noncomputable section
 85414  
 85415  variable {n : Type} [Fintype n] [DecidableEq n]
 85416  
 85417  /-! ## A — invariância modular de graça: o canto espectral é fixo pelo fluxo -/
 85418  
 85419  /-- [KERNEL] ★ O CANTO ESPECTRAL É FIXO PELO FLUXO: se `H` comuta com o
 85420      estado `ρ`, então TODA função espectral `cfc f H` (em particular a
 85421      projeção-janela `P_F = 1_{[0,ε]}(H)`) é fixa pelo fluxo modular:
 85422      `σ_t(cfc f H) = cfc f H`. A exigência `[P_F, λ(s)] = 0` do gate é
 85423      AUTOMÁTICA para cantos construídos funcionalmente de um `H`
 85424      compatível com o gerador modular. -/
 85425  theorem corner_fixed_by_flow (ρ H : Matrix n n ℂ) (h : Commute ρ H)
 85426      (f : ℝ → ℝ) (t : ℝ) :
 85427      sigma ρ t (cfc f H) = cfc f H :=
 85428    sigma_fixed_of_commute ρ (cfc f H) ((h.symm.cfc_real f).symm) t
 85429  
 85430  /-! ## B — o no-go como teorema positivo: traço finito ⟹ não θ-fixo -/
 85431  
 85432  /-- [KERNEL] ★ TRAÇO NÃO-NULO PROÍBE A FIXAÇÃO DUAL: com a lei de escala
 85433      de Takesaki, `τ(m) ≠ 0 ⟹ θ_{s₀}(m) ≠ m` para todo `s₀ > 0` — a
 85434      contrapositiva da obstrução v45. O requisito `θ_s(P_F) ≠ P_F` do
 85435      gate NÃO precisa ser imposto: qualquer canto de traço finito
 85436      positivo o satisfaz POR TEOREMA (o no-go da casa virou bússola e
 85437      agora virou lei). -/
 85438  theorem DualScalingData.finite_trace_not_fixed {M : Type} (D : DualScalingData M)
 85439      {s₀ : ℝ} (hs : 0 < s₀) {m : M} (htau : D.tau m ≠ 0) :
 85440      D.theta s₀ m ≠ m :=
 85441    fun hfix => htau (D.fixed_tau_zero hs hfix)
 85442  
 85443  /-! ## C — a família do canto no produto cruzado finito (v44) -/
 85444  
 85445  variable {G : Type} [Group G] [Fintype G] [DecidableEq G]
 85446  
 85447  /-- A FAMÍLIA DO CANTO: para cada região finita `S ⊆ G`, o projetor
 85448      bloco-diagonal `P(S) = diag(1_{p.1 ∈ S})` no produto cruzado
 85449      `M_{G×n}` — a sombra finita da rede local `𝒪 ↦ P_F(𝒪)`. -/
 85450  def cornerProj (S : Finset G) : Matrix (G × n) (G × n) ℂ :=
 85451    Matrix.diagonal fun p => if p.1 ∈ S then 1 else 0
 85452  
 85453  @[simp] theorem cornerProj_apply (S : Finset G) (p q : G × n) :
 85454      cornerProj (n := n) S p q
 85455        = if p = q then (if p.1 ∈ S then (1 : ℂ) else 0) else 0 := by
 85456    by_cases h : p = q
 85457    · subst h
 85458      simp [cornerProj]
 85459    · simp [cornerProj, h]
 85460  
 85461  /-- [KERNEL] `P(S)` é IDEMPOTENTE. -/
 85462  theorem cornerProj_idem (S : Finset G) :
 85463      cornerProj (n := n) S * cornerProj S = cornerProj S := by
 85464    unfold cornerProj
 85465    rw [diagonal_mul_diagonal]
 85466    congr 1
 85467    funext p
 85468    by_cases h : p.1 ∈ S <;> simp [h]
 85469  
 85470  /-- [KERNEL] `P(S)` é AUTOADJUNTO: projeção ortogonal genuína. -/
 85471  theorem cornerProj_conjTranspose (S : Finset G) :
 85472      (cornerProj (n := n) S)ᴴ = cornerProj S := by
 85473    unfold cornerProj
 85474    rw [diagonal_conjTranspose]
 85475    congr 1
 85476    funext p
 85477    by_cases h : p.1 ∈ S <;> simp [h]
 85478  
 85479  /-- [KERNEL] ★ LOCALIZAÇÃO/ISOTONIA: `S₁ ⊆ S₂ ⟹ P(S₁)·P(S₂) = P(S₁)` —
 85480      a região menor vive DENTRO da maior (`P(S₁) ≼ P(S₂)` como projeções;
 85481      o axioma de isotonia da rede local, na sombra finita). -/
 85482  theorem cornerProj_mono {S₁ S₂ : Finset G} (hS : S₁ ⊆ S₂) :
 85483      cornerProj (n := n) S₁ * cornerProj S₂ = cornerProj S₁ := by
 85484    unfold cornerProj
 85485    rw [diagonal_mul_diagonal]
 85486    congr 1
 85487    funext p
 85488    by_cases h1 : p.1 ∈ S₁
 85489    · simp [h1, hS h1]
 85490    · simp [h1]
 85491  
 85492  /-- [KERNEL] ★ COVARIÂNCIA: `λ_g·P(S)·λ_gᴴ = P(g·S)` — o unitário do
 85493      grupo TRANSPORTA a região (`U(g)P_F(𝒪)U(g)* = P_F(g𝒪)`, o axioma de
 85494      covariância da rede, na sombra finita; a MESMA λ_g do peso dual). -/
 85495  theorem lam_conj_cornerProj (g : G) (S : Finset G) :
 85496      lam (n := n) g * cornerProj S * (lam g)ᴴ
 85497        = cornerProj (S.image fun a => g * a) := by
 85498    rw [lam_conjTranspose]
 85499    ext p q
 85500    rw [mul_lam_apply, lam_mul_apply]
 85501    rcases eq_or_ne p q with h | h
 85502    · subst h
 85503      simp only [cornerProj_apply]
 85504      have hmem : (g⁻¹ * p.1 ∈ S) ↔ (p.1 ∈ S.image fun a => g * a) := by
 85505        constructor
 85506        · intro hin
 85507          exact Finset.mem_image.mpr ⟨g⁻¹ * p.1, hin, by rw [mul_inv_cancel_left]⟩
 85508        · intro hin
 85509          rcases Finset.mem_image.mp hin with ⟨a, ha, hga⟩
 85510          rwa [← hga, inv_mul_cancel_left]
 85511      by_cases hin : g⁻¹ * p.1 ∈ S
 85512      · rw [if_pos hin, if_pos (hmem.mp hin)]
 85513      · rw [if_neg hin, if_neg (fun hc => hin (hmem.mpr hc))]
 85514    · have hne : (g⁻¹ * p.1, p.2) ≠ (g⁻¹ * q.1, q.2) := by
 85515        intro hc
 85516        apply h
 85517        injection hc with h1 h2
 85518        exact Prod.ext (mul_left_cancel h1) h2
 85519      simp only [cornerProj_apply, if_neg hne, if_neg h]
 85520  
 85521  /-- [KERNEL] ★ TRAÇO FINITO DA REGIÃO: `Tr P(S) = |S|·n` — positivo
 85522      exatamente quando a região é não-vazia; a contabilidade honesta do
 85523      canto (no core genuíno, `0 < τ(P_F) < ∞` com a escala inscrita pelo
 85524      Um [POSTULATE ω(I)=1]). -/
 85525  theorem trace_cornerProj (S : Finset G) :
 85526      (cornerProj (n := n) S).trace = ((S.card * Fintype.card n : ℕ) : ℂ) := by
 85527    unfold cornerProj
 85528    rw [Matrix.trace_diagonal, Fintype.sum_prod_type]
 85529    have h : ∀ g : G, (∑ _i : n, (if g ∈ S then (1 : ℂ) else 0))
 85530        = if g ∈ S then (Fintype.card n : ℂ) else 0 := by
 85531      intro g
 85532      by_cases hg : g ∈ S <;> simp [hg, Finset.card_univ]
 85533    rw [Finset.sum_congr rfl fun g _ => h g, Finset.sum_ite_mem,
 85534      Finset.univ_inter, Finset.sum_const, nsmul_eq_mul]
 85535    push_cast
 85536    ring
 85537  
 85538  /-- [KERNEL] O CANTO COMUTA COM A BASE: `P(S)·π(a) = π(a)·P(S)` — o
 85539      projetor da região é bloco-escalar (o mesmo mecanismo da ação dual). -/
 85540  theorem cornerProj_comm_piRep (u : G →* Matrix.unitaryGroup n ℂ)
 85541      (S : Finset G) (a : Matrix n n ℂ) :
 85542      cornerProj (n := n) S * piRep u a = piRep u a * cornerProj S := by
 85543    ext p q
 85544    simp only [cornerProj, Matrix.diagonal_mul, Matrix.mul_diagonal, piRep_apply]
 85545    rcases eq_or_ne p.1 q.1 with h | h
 85546    · rw [h]
 85547      exact mul_comm _ _
 85548    · simp only [if_neg h, mul_zero, zero_mul]
 85549  
 85550  /-- [KERNEL] ★ INVARIÂNCIA MODULAR DO CANTO: `P(S)` comuta com o fluxo
 85551      modular do peso dual `(πρ)^{it}` — `[P_F, λ_φ(s)] = 0` do gate, na
 85552      sombra finita: o canto atravessa a dinâmica sem deformar. -/
 85553  theorem cornerProj_comm_modPow (u : G →* Matrix.unitaryGroup n ℂ)
 85554      {ρ : Matrix n n ℂ} (hρ : ρ.PosDef) (S : Finset G) (t : ℝ) :
 85555      cornerProj (n := n) S * modPow (piRep u ρ) t
 85556        = modPow (piRep u ρ) t * cornerProj S := by
 85557    rw [modPow_piRep u hρ]
 85558    exact cornerProj_comm_piRep u S (modPow ρ t)
 85559  
 85560  /-- [KERNEL] O canto da região TOTAL é a identidade: `P(G) = 1` — a
 85561      família esgota o palco (τ-normalização do todo = ω(I)=1 em forma
 85562      finita). -/
 85563  theorem cornerProj_univ : cornerProj (n := n) (Finset.univ : Finset G) = 1 := by
 85564    unfold cornerProj
 85565    rw [← Matrix.diagonal_one]
 85566    congr 1
 85567    funext p
 85568    simp
 85569  
 85570  end
 85571  
 85572  end TGLExt
 85573  ''',
 85574      "TGLExt/CovariantCorner.lean":
 85575  r'''import TGLExt.TransportWitness
 85576  
 85577  set_option autoImplicit false
 85578  set_option linter.unusedSectionVars false
 85579  
 85580  /-!
 85581  # O canto covariante transportado: a face finita do TEOREMA DO CANTO
 85582    [TGLExt — v55, o "próximo teorema" do memorando construído na face finita]
 85583  
 85584  O memorando (`NAME_FUNCTIONAL_QUANTUM_GRAVITY_GATE.md`, §4) nomeia o gate
 85585  mínimo restante — `TGL_CANONICAL_FINITE_CORNER_THEOREM`: uma família local
 85586  `P_F(𝒪)` com (1) `0 < τ(P_F) < ∞`, (2) invariância pelo transporte modular
 85587  INTERNO, (3) covariância pelo transporte EXTERNO `U(g)P_F(𝒪)U(g)* = P_F(g𝒪)`,
 85588  (4) isotonia. A derivação do operador (v54) corrigiu a FORMA do alvo: não é
 85589  uma projeção estática — é uma FAMÍLIA TRANSPORTADA. Aqui, a face finita
 85590  COMPLETA como termo:
 85591  
 85592  * ★ `trace_cornerProj_pos` — `0 < τ(P(S))` para região não-vazia (com o
 85593    valor exato `|S|·n` do v46: as duas metades de `0 < τ < ∞`);
 85594  * ★ `cornerProj_loewner_mono` — ISOTONIA NA ORDEM DE LOEWNER genuína
 85595    (`S₁ ⊆ S₂ ⟹ P(S₁) ≤ P(S₂)`; o v46 dava a forma produto `P₁P₂ = P₁`);
 85596  * ★ `sigma_fixes_cornerProj` — o transporte INTERNO fixa cada canto
 85597    (`σ_t(P(S)) = P(S)`: condição (2) na forma de transporte do v54);
 85598  * ★ `cornerProj_ne_of_ne` — a família é GENUINAMENTE NÃO-CONSTANTE
 85599    (regiões distintas dão cantos distintos: o transporte externo MOVE);
 85600  * `TransportedCornerFamily` — o TIPO das quatro condições do memorando
 85601    (rígido: o campo `trace_eq` com o valor exato mata os habitantes
 85602    triviais `P ≡ 1` e `P ≡ 0` — a lição v22/v23);
 85603  * ★ o TERMO `canonicalTransportedCorner` (primeiro o termo; existência
 85604    só corolário) — habitado por v46 + v54 + as pedras novas.
 85605  
 85606  O PAR DOS DOIS TRANSPORTES fecha em kernel: o interno (modular) FIXA o
 85607  canto; o externo (grupo) o TRANSPORTA covariantemente — exatamente as
 85608  condições (2)+(3) do memorando, na mesma estrutura.
 85609  
 85610  HONESTIDADE. Isto fecha a face FINITA (grupo finito ⋉ Mₙ; regiões =
 85611  subconjuntos finitos). O TEOREMA ABERTO permanece a mesma família no core
 85612  GENUÍNO: ação contínua de ℝ (semifinito II_∞ do III₁), `U(g)` de Poincaré
 85613  sobre regiões de Minkowski, `0 < τ(P_F) < ∞` com τ o traço do core — e a
 85614  obstrução do v45 (a escala dual) mostra POR QUE o contínuo é o degrau
 85615  irredutível. β JAMAIS entra. Sem sorry, sem axiom. Negativo honesto é
 85616  resultado.
 85617  -/
 85618  
 85619  namespace TGLExt
 85620  
 85621  open Matrix
 85622  open scoped ComplexOrder MatrixOrder
 85623  
 85624  noncomputable section
 85625  
 85626  variable {n : Type} [Fintype n] [DecidableEq n]
 85627  variable {G : Type} [Group G] [Fintype G] [DecidableEq G]
 85628  
 85629  /-- [KERNEL] ★ TRAÇO POSITIVO DA REGIÃO NÃO-VAZIA: `0 < τ(P(S))` — com o
 85630      valor exato `|S|·n` (v46), as duas metades de `0 < τ(P_F) < ∞` do
 85631      memorando ficam em kernel na face finita. -/
 85632  theorem trace_cornerProj_pos [Nonempty n] {S : Finset G} (hS : S.Nonempty) :
 85633      (0 : ℂ) < (cornerProj (n := n) S).trace := by
 85634    rw [trace_cornerProj]
 85635    have hpos : 0 < S.card * Fintype.card n :=
 85636      Nat.mul_pos (Finset.card_pos.mpr hS) Fintype.card_pos
 85637    have : (0 : ℝ) < ((S.card * Fintype.card n : ℕ) : ℝ) := by exact_mod_cast hpos
 85638    exact_mod_cast Complex.zero_lt_real.mpr this
 85639  
 85640  /-- [KERNEL] ★ ISOTONIA NA ORDEM DE LOEWNER: `S₁ ⊆ S₂ ⟹ P(S₁) ≤ P(S₂)` —
 85641      a condição (4) do memorando na ordem genuína dos operadores (a diferença
 85642      é a diagonal indicadora de `S₂ ∖ S₁`, positiva-semidefinida). -/
 85643  theorem cornerProj_loewner_mono {S₁ S₂ : Finset G} (hS : S₁ ⊆ S₂) :
 85644      cornerProj (n := n) S₁ ≤ cornerProj S₂ := by
 85645    rw [Matrix.le_iff]
 85646    unfold cornerProj
 85647    rw [Matrix.diagonal_sub]
 85648    rw [Matrix.posSemidef_diagonal_iff]
 85649    intro p
 85650    by_cases h1 : p.1 ∈ S₁
 85651    · simp [h1, hS h1]
 85652    · by_cases h2 : p.1 ∈ S₂ <;> simp [h1, h2]
 85653  
 85654  /-- [KERNEL] ★ O TRANSPORTE INTERNO FIXA O CANTO: `σ_t(P(S)) = P(S)` — a
 85655      condição (2) do memorando (`Ad λ_φ(s)`-invariância) na forma de
 85656      transporte do v54, composta da invariância modular do v46. -/
 85657  theorem sigma_fixes_cornerProj (u : G →* Matrix.unitaryGroup n ℂ)
 85658      {ρ : Matrix n n ℂ} (hρ : ρ.PosDef) (S : Finset G) (t : ℝ) :
 85659      sigma (piRep u ρ) t (cornerProj (n := n) S) = cornerProj S := by
 85660    unfold sigma
 85661    rw [← cornerProj_comm_modPow u hρ S t, mul_assoc, modPow_mul_neg, mul_one]
 85662  
 85663  /-- [KERNEL] ★ A FAMÍLIA É GENUINAMENTE NÃO-CONSTANTE: regiões distintas
 85664      dão cantos distintos — o transporte EXTERNO (condição (3), v46:
 85665      `λ_g P(S) λ_gᴴ = P(gS)`) move a família de verdade; nada aqui é a
 85666      família constante degenerada. -/
 85667  theorem cornerProj_ne_of_ne [Nonempty n] {S₁ S₂ : Finset G} (h : S₁ ≠ S₂) :
 85668      cornerProj (n := n) S₁ ≠ cornerProj S₂ := by
 85669    obtain ⟨g, hg⟩ : ∃ g, ¬(g ∈ S₁ ↔ g ∈ S₂) := by
 85670      by_contra hall
 85671      push Not at hall
 85672      exact h (Finset.ext_iff.mpr fun a => hall a)
 85673    intro heq
 85674    have hentry : cornerProj (n := n) S₁ (g, Classical.arbitrary n)
 85675        (g, Classical.arbitrary n)
 85676        = cornerProj S₂ (g, Classical.arbitrary n) (g, Classical.arbitrary n) := by
 85677      rw [heq]
 85678    by_cases h1 : g ∈ S₁ <;> by_cases h2 : g ∈ S₂ <;>
 85679      simp [cornerProj_apply, h1, h2] at hentry hg
 85680  
 85681  /-- O TIPO DO TEOREMA DO CANTO (face finita): as quatro condições do
 85682      memorando §4, mais projeção genuína e normalização total. RÍGIDO: o
 85683      campo `trace_eq` (valor exato `|S|·n`) mata os habitantes triviais
 85684      `P ≡ 1` (traço errado em `S ≠ G`) e `P ≡ 0` (traço errado em `S ≠ ∅`,
 85685      e `total` falha) — a família constante não habita este tipo. -/
 85686  structure TransportedCornerFamily (u : G →* Matrix.unitaryGroup n ℂ)
 85687      (ρ : Matrix n n ℂ) where
 85688    /-- a família local `𝒪 ↦ P_F(𝒪)` (regiões = subconjuntos finitos). -/
 85689    P : Finset G → Matrix (G × n) (G × n) ℂ
 85690    /-- projeção: idempotente. -/
 85691    idem : ∀ S, P S * P S = P S
 85692    /-- projeção: autoadjunta. -/
 85693    selfadj : ∀ S, (P S)ᴴ = P S
 85694    /-- (4) ISOTONIA na ordem de Loewner. -/
 85695    isotone : ∀ S₁ S₂, S₁ ⊆ S₂ → P S₁ ≤ P S₂
 85696    /-- (3) COVARIÂNCIA pelo transporte externo: `U(g) P(S) U(g)* = P(gS)`. -/
 85697    covariant : ∀ (g : G) (S : Finset G),
 85698      lam (n := n) g * P S * (lam g)ᴴ = P (S.image fun a => g * a)
 85699    /-- (2) INVARIÂNCIA pelo transporte modular interno: `σ_t(P(S)) = P(S)`. -/
 85700    internal_invariant : ∀ (S : Finset G) (t : ℝ),
 85701      sigma (piRep u ρ) t (P S) = P S
 85702    /-- (1) o TRAÇO da região, exato: `τ(P(S)) = |S|·n` (donde `0 < τ < ∞`
 85703        para regiões não-vazias — traço positivo e finito). -/
 85704    trace_eq : ∀ S, (P S).trace = ((S.card * Fintype.card n : ℕ) : ℂ)
 85705    /-- normalização: a região total é a identidade (`ω(I) = 1` tracial). -/
 85706    total : P Finset.univ = 1
 85707  
 85708  /-- ★ O TERMO: o canto covariante transportado CONSTRUÍDO — a face finita
 85709      do `TGL_CANONICAL_FINITE_CORNER_THEOREM` habitada (v46 dá projeção,
 85710      covariância, traço e total; v55 dá Loewner e o transporte interno). -/
 85711  noncomputable def canonicalTransportedCorner (u : G →* Matrix.unitaryGroup n ℂ)
 85712      {ρ : Matrix n n ℂ} (hρ : ρ.PosDef) : TransportedCornerFamily (n := n) u ρ where
 85713    P := cornerProj (n := n)
 85714    idem := cornerProj_idem
 85715    selfadj := cornerProj_conjTranspose
 85716    isotone := fun _ _ hS => cornerProj_loewner_mono hS
 85717    covariant := fun g S => lam_conj_cornerProj g S
 85718    internal_invariant := fun S t => sigma_fixes_cornerProj u hρ S t
 85719    trace_eq := trace_cornerProj
 85720    total := cornerProj_univ
 85721  
 85722  /-- [KERNEL] ★ EXISTÊNCIA (corolário do termo): o teorema do canto tem
 85723      testemunha na face finita, para todo grupo finito, toda representação
 85724      unitária e todo estado fiel. O ABERTO é o mesmo enunciado no core
 85725      genuíno (ℝ contínuo, Poincaré, II_∞). -/
 85726  theorem canonicalTransportedCorner_exists (u : G →* Matrix.unitaryGroup n ℂ)
 85727      {ρ : Matrix n n ℂ} (hρ : ρ.PosDef) :
 85728      Nonempty (TransportedCornerFamily (n := n) u ρ) :=
 85729    ⟨canonicalTransportedCorner u hρ⟩
 85730  
 85731  end
 85732  
 85733  end TGLExt
 85734  ''',
 85735      "TGLExt/DimensionTrace.lean":
 85736  r'''import TGLExt.SemifiniteSeed
 85737  
 85738  set_option autoImplicit false
 85739  set_option linter.unusedSectionVars false
 85740  set_option maxHeartbeats 1000000
 85741  
 85742  /-!
 85743  # A PONTE DA DIMENSÃO: a camada abstrata dispara sobre o kernel concreto
 85744    [TGLExt — v77, o incremento 2 do programa SemifiniteAnalysis]
 85745  
 85746  O v64 tipou a camada abstrata (SemifiniteTraceData/BreuerGapData) e a
 85747  habitou no modelo-brinquedo ℝ≥0∞. O v76 provou os axiomas do peso no
 85748  traço matricial. Esta pedra constrói a PRIMEIRA INSTÂNCIA GENUÍNA da
 85749  camada abstrata — o reticulado REAL de subespaços de ℝⁿ com τ = dimensão
 85750  — e faz o teorema abstrato de Breuer DISPARAR pela primeira vez sobre o
 85751  kernel de um operador CONCRETO.
 85752  
 85753  O QUE ESTA PEDRA PROVA [KERNEL]:
 85754  
 85755  * `dimTraceData` — τ = dim no reticulado de subespaços: FIEL
 85756    (dim S = 0 ⟹ S = ⊥) e MONÓTONO (S ≤ T ⟹ dim S ≤ dim T) — os campos
 85757    da camada v64 habitados por um reticulado de verdade;
 85758  * ★ `dimension_trace_bot` / `dimension_trace_top_finite` — τ(⊥) = 0 e
 85759    τ(⊤) < ∞ (em dimensão finita, o traço total é finito — a semifinitude
 85760    é a finitude);
 85761  * ★★ `concrete_kernel_weight_via_abstract_layer` — **A PONTE DISPARA**:
 85762    o pacote de gap (ker = ker(H₀−V), gap = ⊤) instancia BreuerGapData na
 85763    camada da dimensão, e o teorema ABSTRATO `breuer_kernel_weight` (v64)
 85764    conclui 0 < dim ker < ∞ para o operador CONCRETO;
 85765  * ★★ `concrete_kernel_full_profile` — O PERFIL COMPLETO DO CANTO
 85766    CONCRETO (v64 × v65 × v77 numa só implicação): com H₀ positivo-definido
 85767    e kernel não-trivial, o peso do canto é POSITIVO, FINITO e LIMITADO
 85768    PELO POSTO DA INSCRIÇÃO (dim ker ≤ posto V).
 85769  
 85770  HONESTIDADE: dimensão finita — o tijolo 2; o contínuo (subespaços
 85771  fechados de Hilbert ∞-dim, τ semifinito genuíno, afiliação) segue o
 85772  programa. β jamais literal. Sem sorry, sem axiom.
 85773  -/
 85774  
 85775  namespace TGLExt
 85776  
 85777  open scoped ENNReal
 85778  open Matrix
 85779  
 85780  noncomputable section
 85781  
 85782  variable {n : Type} [Fintype n] [DecidableEq n]
 85783  
 85784  /-- [DATA — a 1ª instância GENUÍNA da camada v64] o reticulado REAL de
 85785      subespaços de ℝⁿ com τ = dimensão: fiel e monótono. -/
 85786  def dimTraceData (n : Type) [Fintype n] :
 85787      SemifiniteTraceData (Submodule ℝ (n → ℝ)) where
 85788    tau := fun S => (Module.finrank ℝ S : ℝ≥0∞)
 85789    mono := by
 85790      intro p q hpq
 85791      exact_mod_cast Submodule.finrank_mono hpq
 85792    faithful := by
 85793      intro p hp
 85794      have h0 : Module.finrank ℝ p = 0 := by exact_mod_cast hp
 85795      exact (Submodule.finrank_eq_zero (R := ℝ)).mp h0
 85796  
 85797  /-- [KERNEL] ★ τ(⊥) = 0 — o vazio não pesa. -/
 85798  theorem dimension_trace_bot :
 85799      (dimTraceData n).tau ⊥ = 0 := by
 85800    simp [dimTraceData]
 85801  
 85802  /-- [KERNEL] ★ τ(⊤) < ∞ — em dimensão finita o traço total é finito
 85803      (a semifinitude é a finitude). -/
 85804  theorem dimension_trace_top_finite :
 85805      (dimTraceData n).tau ⊤ < ⊤ := by
 85806    simp only [dimTraceData]
 85807    exact ENNReal.natCast_lt_top _
 85808  
 85809  /-- [DATA] o pacote de gap CONCRETO: ker = ker(H₀−V) no reticulado da
 85810      dimensão, gap = ⊤ (finito em dimensão finita). -/
 85811  def concreteKernelPackage (H0 V : Matrix n n ℝ)
 85812      (hker : LinearMap.ker (H0 - V).mulVecLin ≠ ⊥) :
 85813      BreuerGapData (Submodule ℝ (n → ℝ)) (dimTraceData n) where
 85814    ker := LinearMap.ker (H0 - V).mulVecLin
 85815    gap := ⊤
 85816    ker_le_gap := le_top
 85817    gap_finite := dimension_trace_top_finite
 85818    ker_ne_bot := hker
 85819  
 85820  /-- [KERNEL] ★★ A PONTE DISPARA: o teorema ABSTRATO de Breuer (v64)
 85821      conclui, para o kernel do operador CONCRETO H₀ − V,
 85822      0 < dim(ker) < ∞ — a camada abstrata e o operador real se tocam. -/
 85823  theorem concrete_kernel_weight_via_abstract_layer (H0 V : Matrix n n ℝ)
 85824      (hker : LinearMap.ker (H0 - V).mulVecLin ≠ ⊥) :
 85825      0 < (dimTraceData n).tau (LinearMap.ker (H0 - V).mulVecLin) ∧
 85826        (dimTraceData n).tau (LinearMap.ker (H0 - V).mulVecLin) < ⊤ :=
 85827    breuer_kernel_weight (concreteKernelPackage H0 V hker)
 85828  
 85829  /-- [KERNEL] ★★ O PERFIL COMPLETO DO CANTO CONCRETO (v64 × v65 × v77):
 85830      com H₀ positivo-definido e kernel não-trivial, o peso do canto é
 85831      POSITIVO, FINITO e LIMITADO PELO POSTO DA INSCRIÇÃO — as três
 85832      cláusulas do (B3) físico, numa só implicação, sobre o operador real. -/
 85833  theorem concrete_kernel_full_profile (H0 V : Matrix n n ℝ)
 85834      (hpd : ∀ x : n → ℝ, x ≠ 0 → 0 < x ⬝ᵥ (H0 *ᵥ x))
 85835      (hker : LinearMap.ker (H0 - V).mulVecLin ≠ ⊥) :
 85836      (0 < (dimTraceData n).tau (LinearMap.ker (H0 - V).mulVecLin) ∧
 85837        (dimTraceData n).tau (LinearMap.ker (H0 - V).mulVecLin) < ⊤) ∧
 85838        Module.finrank ℝ (LinearMap.ker (H0 - V).mulVecLin) ≤
 85839          Module.finrank ℝ (LinearMap.range V.mulVecLin) :=
 85840    ⟨concrete_kernel_weight_via_abstract_layer H0 V hker,
 85841      kernel_dim_le_rank_of_perturbation H0 V hpd⟩
 85842  
 85843  end
 85844  
 85845  end TGLExt
 85846  ''',
 85847      "TGLExt/ThreeLocksCorner.lean":
 85848  r'''import TGLExt.DimensionTrace
 85849  import TGL.FiniteThreeLocks
 85850  
 85851  set_option autoImplicit false
 85852  set_option linter.unusedSectionVars false
 85853  set_option maxHeartbeats 1000000
 85854  
 85855  /-!
 85856  # O CANTO DOS THREE LOCKS PELA PONTE DA DIMENSÃO
 85857    [TGLExt — v79, o Certificado II elevado a teorema de kernel]
 85858  
 85859  O v77 fez o teorema abstrato de Breuer (v64) disparar sobre um operador
 85860  concreto genérico (H₀ − V sobre ℝⁿ). Esta pedra o dispara sobre O OPERADOR
 85861  DA TEORIA: `H3L = Dc*Dc + Db*Db + Dz*Dz` — os Three Locks da Ponte
 85862  Einstein–Cartan–Miguel, a face finita da hipótese H1
 85863  (TGL_INTERNAL_SUSY_RELATIVE_GAP), o mesmo operador que o Certificado II
 85864  instancia numericamente no runtime do um.py (gap 0,0481, zero isolado,
 85865  Nome = 1).
 85866  
 85867  O QUE ESTA PEDRA PROVA [KERNEL]:
 85868  
 85869  * `dimTraceDataOver` — a ponte da dimensão GENERALIZADA: τ = dim é camada
 85870    tracial semifinita FIEL e MONÓTONA sobre o reticulado de subespaços de
 85871    QUALQUER espaço de dimensão finita sobre QUALQUER corpo (v77 era ℝⁿ;
 85872    agora ℂ entra — o corpo dos Three Locks);
 85873  * ★ `dimension_trace_over_top_finite` — τ(⊤) < ∞ em qualquer corpo
 85874    (a semifinitude é a finitude, agora sem privilégio de ℝ);
 85875  * ★ `threeLocks_ker_ne_bot_of_witness` — a PORTA: um habitante não nulo
 85876    das três fechaduras (Dc x = Db x = Dz x = 0, x ≠ 0) força ker H3L ≠ ⊥;
 85877  * ★★ `three_locks_corner_weight` — O CERTIFICADO II EM KERNEL: o pacote
 85878    (ker H3L, gap = ⊤) instancia BreuerGapData na camada da dimensão sobre ℂ
 85879    e o teorema ABSTRATO `breuer_kernel_weight` (v64) conclui
 85880    0 < τ(ker H3L) < ∞ para o operador dos Three Locks;
 85881  * ★ `three_locks_corner_weight_eq_dim` — o peso abstrato É o observável
 85882    do runtime: τ(ker H3L) = dim(canto) = Tr(P_F) (por definição — `rfl`);
 85883  * ★ `three_locks_name_is_one` — o NOME normalizado do canto é 1
 85884    (τ_F(P_F) = 1, v58×v64×v79): ker ≠ ⊥ ⟹ dim > 0 ⟹ dim/dim = 1;
 85885  * ★ `corner_le_each_lock` / `three_locks_corner_dim_le` — o canto vive
 85886    SOB cada fechadura e seu peso é limitado pela dimensão da inscrição
 85887    (dim ker H3L ≤ n);
 85888  * ★★ `three_locks_corner_full_profile` — O PERFIL COMPLETO (v58×v64×v77×v79
 85889    numa só implicação): de UMA testemunha explícita nas três fechaduras
 85890    seguem peso POSITIVO ∧ FINITO ∧ Nome = 1 — as cláusulas de H1 na face
 85891    finita, agora TEOREMA, não medida.
 85892  
 85893  HONESTIDADE: dimensão finita — NÃO é prova de fator III₁; a EXISTÊNCIA da
 85894  testemunha (x ≠ 0 nas três fechaduras) é hipótese aqui e é exatamente o que
 85895  a rede concreta do Certificado II exibe numericamente no runtime — o kernel
 85896  prova tudo A JUSANTE dela. β jamais literal. Sem sorry, sem axiom.
 85897  -/
 85898  
 85899  namespace TGLExt
 85900  
 85901  open scoped ENNReal
 85902  open TGL.FiniteThreeLocks
 85903  
 85904  noncomputable section
 85905  
 85906  /- ═══════════ 1. A ponte da dimensão generalizada (qualquer corpo) ═══════════ -/
 85907  
 85908  /-- [DATA — v77 generalizado] τ = dim no reticulado de subespaços de um
 85909      espaço de dimensão finita sobre um corpo qualquer: FIEL e MONÓTONO.
 85910      O ℝⁿ do v77 dá lugar ao corpo dos Three Locks (ℂ). -/
 85911  def dimTraceDataOver (K V : Type) [Field K] [AddCommGroup V] [Module K V]
 85912      [FiniteDimensional K V] : SemifiniteTraceData (Submodule K V) where
 85913    tau := fun S => (Module.finrank K S : ℝ≥0∞)
 85914    mono := by
 85915      intro p q hpq
 85916      exact_mod_cast Submodule.finrank_mono hpq
 85917    faithful := by
 85918      intro p hp
 85919      have h0 : Module.finrank K p = 0 := by exact_mod_cast hp
 85920      exact (Submodule.finrank_eq_zero (R := K)).mp h0
 85921  
 85922  variable (K V : Type) [Field K] [AddCommGroup V] [Module K V] [FiniteDimensional K V]
 85923  
 85924  /-- [KERNEL] ★ τ(⊤) < ∞ sobre QUALQUER corpo — a semifinitude é a
 85925      finitude, sem privilégio de ℝ. -/
 85926  theorem dimension_trace_over_top_finite :
 85927      (dimTraceDataOver K V).tau ⊤ < ⊤ := by
 85928    simp only [dimTraceDataOver]
 85929    exact ENNReal.natCast_lt_top _
 85930  
 85931  /- ═══════════ 2. O canto dos Three Locks entra na camada ═══════════ -/
 85932  
 85933  variable {n : ℕ}
 85934  variable (Dc Db Dz : EuclideanSpace ℂ (Fin n) →ₗ[ℂ] EuclideanSpace ℂ (Fin n))
 85935  
 85936  /-- [DATA] a camada da dimensão sobre o espaço dos Three Locks. -/
 85937  def threeLocksDimTrace (n : ℕ) :
 85938      SemifiniteTraceData (Submodule ℂ (EuclideanSpace ℂ (Fin n))) :=
 85939    dimTraceDataOver ℂ (EuclideanSpace ℂ (Fin n))
 85940  
 85941  /-- [KERNEL] ★ a PORTA: um habitante não nulo das três fechaduras força
 85942      o canto a ser não-trivial — `ker H3L ≠ ⊥`. É exatamente esta hipótese
 85943      que a rede concreta do Certificado II exibe no runtime. -/
 85944  theorem threeLocks_ker_ne_bot_of_witness
 85945      (x : EuclideanSpace ℂ (Fin n)) (hx : x ≠ 0)
 85946      (hc : Dc x = 0) (hb : Db x = 0) (hz : Dz x = 0) :
 85947      LinearMap.ker (H3L Dc Db Dz) ≠ ⊥ := by
 85948    intro h
 85949    have hmem : x ∈ LinearMap.ker (H3L Dc Db Dz) :=
 85950      (mem_ker_H3L_iff Dc Db Dz x).mpr ⟨hc, hb, hz⟩
 85951    rw [h, Submodule.mem_bot] at hmem
 85952    exact hx hmem
 85953  
 85954  /-- [DATA] o pacote de gap dos THREE LOCKS: ker = ker H3L no reticulado
 85955      da dimensão sobre ℂ, gap = ⊤ (finito em dimensão finita). -/
 85956  def threeLocksCornerPackage
 85957      (hker : LinearMap.ker (H3L Dc Db Dz) ≠ ⊥) :
 85958      BreuerGapData (Submodule ℂ (EuclideanSpace ℂ (Fin n)))
 85959        (threeLocksDimTrace n) where
 85960    ker := LinearMap.ker (H3L Dc Db Dz)
 85961    gap := ⊤
 85962    ker_le_gap := le_top
 85963    gap_finite := dimension_trace_over_top_finite ℂ (EuclideanSpace ℂ (Fin n))
 85964    ker_ne_bot := hker
 85965  
 85966  /- ═══════════ 3. Os teoremas do canto ═══════════ -/
 85967  
 85968  /-- [KERNEL] ★★ O CERTIFICADO II EM KERNEL: o teorema ABSTRATO de Breuer
 85969      (v64) dispara sobre o operador DA TEORIA — para o canto dos Three
 85970      Locks, 0 < τ(ker H3L) < ∞. A face finita de H1 deixa de ser só medida
 85971      de runtime e vira teorema. -/
 85972  theorem three_locks_corner_weight
 85973      (hker : LinearMap.ker (H3L Dc Db Dz) ≠ ⊥) :
 85974      0 < (threeLocksDimTrace n).tau (LinearMap.ker (H3L Dc Db Dz)) ∧
 85975        (threeLocksDimTrace n).tau (LinearMap.ker (H3L Dc Db Dz)) < ⊤ :=
 85976    breuer_kernel_weight (threeLocksCornerPackage Dc Db Dz hker)
 85977  
 85978  /-- [KERNEL] ★ o peso abstrato É o observável do runtime: τ(ker H3L)
 85979      coincide por DEFINIÇÃO com a dimensão do canto — o Tr(P_F) que o
 85980      Certificado II mede (tr(P_F) = 4 na rede concreta). -/
 85981  theorem three_locks_corner_weight_eq_dim :
 85982      (threeLocksDimTrace n).tau (LinearMap.ker (H3L Dc Db Dz))
 85983        = (cornerDim Dc Db Dz : ℝ≥0∞) := rfl
 85984  
 85985  /-- [KERNEL] ★ o NOME do canto é 1 (τ_F(P_F) = 1): do canto não-trivial
 85986      segue dim > 0 e o traço normalizado é exatamente 1 — a normalização
 85987      do Nome (v58) agora deduzida da não-trivialidade, não assumida. -/
 85988  theorem three_locks_name_is_one
 85989      (hker : LinearMap.ker (H3L Dc Db Dz) ≠ ⊥) :
 85990      (cornerDim Dc Db Dz : ℝ) / (cornerDim Dc Db Dz : ℝ) = 1 := by
 85991    have hpos : 0 < cornerDim Dc Db Dz := by
 85992      rcases Nat.eq_zero_or_pos (cornerDim Dc Db Dz) with h0 | h
 85993      · exact absurd ((Submodule.finrank_eq_zero (R := ℂ)).mp h0) hker
 85994      · exact h
 85995    exact normalizedCornerTrace_PF Dc Db Dz hpos
 85996  
 85997  /-- [KERNEL] ★ o canto vive SOB cada fechadura: ker H3L ≤ ker Dc
 85998      (e por simetria da interseção, sob as outras duas). -/
 85999  theorem corner_le_each_lock :
 86000      LinearMap.ker (H3L Dc Db Dz) ≤ LinearMap.ker Dc := by
 86001    rw [ker_H3L_eq_threeLocks]
 86002    exact le_trans inf_le_left inf_le_left
 86003  
 86004  /-- [KERNEL] ★ o peso do canto é limitado pela dimensão da inscrição:
 86005      dim(ker H3L) ≤ n — o eco do "≤ posto" (v65) na face dos Three Locks. -/
 86006  theorem three_locks_corner_dim_le :
 86007      cornerDim Dc Db Dz ≤ n := by
 86008    have h := Submodule.finrank_le (LinearMap.ker (H3L Dc Db Dz))
 86009    rwa [finrank_euclideanSpace_fin] at h
 86010  
 86011  /-- [KERNEL] ★★ O PERFIL COMPLETO DO CANTO DOS THREE LOCKS
 86012      (v58 × v64 × v77 × v79 numa só implicação): de UMA testemunha
 86013      explícita nas três fechaduras seguem peso POSITIVO ∧ FINITO ∧
 86014      Nome = 1 ∧ dim ≤ n — as cláusulas de H1 na face finita como TEOREMA.
 86015      A rede concreta do Certificado II fornece a testemunha; o kernel
 86016      prova tudo a jusante. -/
 86017  theorem three_locks_corner_full_profile
 86018      (x : EuclideanSpace ℂ (Fin n)) (hx : x ≠ 0)
 86019      (hc : Dc x = 0) (hb : Db x = 0) (hz : Dz x = 0) :
 86020      ((0 < (threeLocksDimTrace n).tau (LinearMap.ker (H3L Dc Db Dz)) ∧
 86021        (threeLocksDimTrace n).tau (LinearMap.ker (H3L Dc Db Dz)) < ⊤) ∧
 86022        (cornerDim Dc Db Dz : ℝ) / (cornerDim Dc Db Dz : ℝ) = 1) ∧
 86023        cornerDim Dc Db Dz ≤ n := by
 86024    have hker := threeLocks_ker_ne_bot_of_witness Dc Db Dz x hx hc hb hz
 86025    exact ⟨⟨three_locks_corner_weight Dc Db Dz hker,
 86026            three_locks_name_is_one Dc Db Dz hker⟩,
 86027           three_locks_corner_dim_le Dc Db Dz⟩
 86028  
 86029  end
 86030  
 86031  end TGLExt
 86032  ''',
 86033      "TGLExt/SemifiniteLattice.lean":
 86034  r'''import TGLExt.ThreeLocksCorner
 86035  
 86036  set_option autoImplicit false
 86037  set_option linter.unusedSectionVars false
 86038  set_option maxHeartbeats 1000000
 86039  
 86040  /-!
 86041  # O RETICULADO GENUINAMENTE SEMIFINITO: a morada ∞-dim da camada da dimensão
 86042    [TGLExt — v80, o incremento 3 do programa SemifiniteAnalysis]
 86043  
 86044  O v77 habitou a camada abstrata (v64) em dimensão finita; o v79 a disparou
 86045  sobre o operador da teoria. MAS em dimensão finita a semifinitude é a
 86046  finitude (τ(⊤)<∞) — o gap = ⊤ sempre serve, e a correção da Resposta 8
 86047  (gap LOCAL, não global) parece opcional. Esta pedra remove a hipótese de
 86048  finitude do espaço ambiente e mostra que, em dimensão INFINITA:
 86049  
 86050  * o traço da dimensão continua camada tracial FIEL e MONÓTONA — mas agora
 86051    GENUINAMENTE semifinita: τ(⊤) = ⊤ e todo subespaço não-trivial domina
 86052    um subespaço de peso finito (= 1, o átomo);
 86053  * **o gap GLOBAL é IMPOSSÍVEL POR TEOREMA** — a correção da parede (v64,
 86054    Resposta 8: "o certo é o GAP LOCAL") deixa de ser escolha e vira
 86055    NECESSIDADE do reticulado;
 86056  * o Breuer LOCAL dispara: kernel não-trivial sob um gap de dimensão
 86057    finita ⟹ 0 < τ(ker) < ∞ — num espaço onde o todo pesa ⊤;
 86058  * a morada existe: ℕ →₀ K é genuinamente ∞-dim e o pacote local é
 86059    HABITADO nela, com τ(ker) = 1 = ω(I) e τ(⊤) = ⊤.
 86060  
 86061  O QUE ESTA PEDRA PROVA [KERNEL]:
 86062  
 86063  * `semifiniteDimTrace` — [DATA] τ = dim-ou-⊤ sobre Submodule K V, SEM
 86064    hipótese de finitude em V: fiel + monótona (a 1ª instância da camada
 86065    v64 que NÃO é um caso finito disfarçado);
 86066  * ★ `semifinite_trace_bot` / ★ `semifinite_trace_atom` — τ(⊥) = 0 e
 86067    τ(K·x) = 1 para x ≠ 0: O ÁTOMO PESA 1 — ω(I) = 1 no reticulado;
 86068  * ★★ `semifinite_trace_is_semifinite` — O AXIOMA DA SEMIFINITUDE, agora
 86069    genuíno: todo S ≠ ⊥ contém T ≠ ⊥ com τ(T) = 1 < ∞ (o Nome habita todo
 86070    canto não-trivial);
 86071  * ★ `semifinite_trace_top_infinite` — em ∞-dim, τ(⊤) = ⊤ (o todo pesa
 86072    infinito — o território II_∞ no nível do reticulado);
 86073  * ★★ `global_gap_impossible_infinite_dim` — **a REFUTAÇÃO do global como
 86074    teorema**: em ∞-dim NÃO existe gap = ⊤ com peso finito; o certificado
 86075    local do v64 é a ÚNICA porta (eco em reticulado do
 86076    global_tau_compactness_refuted);
 86077  * ★★ `infinite_dim_local_breuer_weight` — o Breuer abstrato (v64) dispara
 86078    em ∞-dim: ker ≠ ⊥ sob gap de dim finita ⟹ 0 < τ(ker) < ∞, e o kernel
 86079    é finito-dimensional (a inscrição é finita DENTRO do infinito);
 86080  * ★ `not_finiteDimensional_finsupp` — ℕ →₀ K é genuinamente ∞-dim
 86081    (a morada concreta existe);
 86082  * ★★ `first_infinite_dim_inhabitant` — o pacote local de Breuer é
 86083    HABITADO em ℕ →₀ K: τ(ker) = 1 = ω(I) num espaço com τ(⊤) = ⊤.
 86084  
 86085  HONESTIDADE: reticulado de TODOS os subespaços (face algébrica) — o
 86086  reticulado de projeções ORTOGONAIS de um Hilbert ∞-dim (subespaços
 86087  FECHADOS, comutantes, normalidade do τ) é o próximo tijolo; nada aqui é
 86088  III₁; nenhuma flag do fecho se move. β jamais literal. Sem sorry, sem axiom.
 86089  -/
 86090  
 86091  namespace TGLExt
 86092  
 86093  open scoped ENNReal
 86094  
 86095  noncomputable section
 86096  
 86097  variable (K : Type) [Field K] {V : Type} [AddCommGroup V] [Module K V]
 86098  
 86099  /-- [DEF] dimensão-ou-⊤: o peso de um subespaço é sua dimensão se finita,
 86100      e ⊤ caso contrário. -/
 86101  noncomputable def dimOrTop (S : Submodule K V) : ℝ≥0∞ :=
 86102    open Classical in
 86103    if FiniteDimensional K S then (Module.finrank K S : ℝ≥0∞) else ⊤
 86104  
 86105  theorem dimOrTop_of_finite {S : Submodule K V} (h : FiniteDimensional K S) :
 86106      dimOrTop K S = (Module.finrank K S : ℝ≥0∞) := by
 86107    unfold dimOrTop
 86108    exact if_pos h
 86109  
 86110  theorem dimOrTop_of_infinite {S : Submodule K V} (h : ¬FiniteDimensional K S) :
 86111      dimOrTop K S = ⊤ := by
 86112    unfold dimOrTop
 86113    exact if_neg h
 86114  
 86115  /-- [KERNEL] o peso é finito EXATAMENTE nos subespaços de dimensão finita. -/
 86116  theorem dimOrTop_lt_top_iff {S : Submodule K V} :
 86117      dimOrTop K S < ⊤ ↔ FiniteDimensional K S := by
 86118    constructor
 86119    · intro h
 86120      by_contra hS
 86121      rw [dimOrTop_of_infinite K hS] at h
 86122      exact lt_irrefl ⊤ h
 86123    · intro h
 86124      rw [dimOrTop_of_finite K h]
 86125      exact ENNReal.natCast_lt_top _
 86126  
 86127  variable (V) in
 86128  /-- [DATA — a 1ª instância GENUINAMENTE SEMIFINITA da camada v64] τ = dim-ou-⊤
 86129      no reticulado de TODOS os subespaços de V, SEM hipótese de finitude no
 86130      ambiente: FIEL e MONÓTONA. -/
 86131  def semifiniteDimTrace : SemifiniteTraceData (Submodule K V) where
 86132    tau := fun S => dimOrTop K S
 86133    mono := by
 86134      intro p q hpq
 86135      by_cases hq : FiniteDimensional K q
 86136      · haveI := hq
 86137        haveI hp : FiniteDimensional K p :=
 86138          (Submodule.comapSubtypeEquivOfLe hpq).finiteDimensional
 86139        rw [dimOrTop_of_finite K hp, dimOrTop_of_finite K hq]
 86140        have hle : Module.finrank K p ≤ Module.finrank K q := by
 86141          calc Module.finrank K p
 86142              = Module.finrank K (p.comap q.subtype) :=
 86143                (Submodule.comapSubtypeEquivOfLe hpq).finrank_eq.symm
 86144            _ ≤ Module.finrank K q := Submodule.finrank_le _
 86145        exact_mod_cast hle
 86146      · rw [dimOrTop_of_infinite K hq]
 86147        exact le_top
 86148    faithful := by
 86149      intro p hp
 86150      by_cases hpf : FiniteDimensional K p
 86151      · haveI := hpf
 86152        rw [dimOrTop_of_finite K hpf] at hp
 86153        have h0 : Module.finrank K p = 0 := by exact_mod_cast hp
 86154        exact (Submodule.finrank_eq_zero (R := K)).mp h0
 86155      · rw [dimOrTop_of_infinite K hpf] at hp
 86156        exact absurd hp ENNReal.top_ne_zero
 86157  
 86158  /-- [KERNEL] ★ τ(⊥) = 0 — o vazio não pesa (agora sem finitude ambiente). -/
 86159  theorem semifinite_trace_bot :
 86160      (semifiniteDimTrace K V).tau ⊥ = 0 := by
 86161    have : FiniteDimensional K (⊥ : Submodule K V) := inferInstance
 86162    show dimOrTop K (⊥ : Submodule K V) = 0
 86163    rw [dimOrTop_of_finite K this]
 86164    simp
 86165  
 86166  /-- [KERNEL] ★ O ÁTOMO PESA 1: τ(K·x) = 1 para x ≠ 0 — ω(I) = 1 no
 86167      reticulado; a linha do Um pesa exatamente a identidade. -/
 86168  theorem semifinite_trace_atom (x : V) (hx : x ≠ 0) :
 86169      (semifiniteDimTrace K V).tau (K ∙ x) = 1 := by
 86170    have hfd : FiniteDimensional K (K ∙ x) := inferInstance
 86171    show dimOrTop K (K ∙ x) = 1
 86172    rw [dimOrTop_of_finite K hfd, finrank_span_singleton hx]
 86173    simp
 86174  
 86175  /-- [KERNEL] ★★ O AXIOMA DA SEMIFINITUDE, genuíno: todo subespaço
 86176      não-trivial CONTÉM um subespaço de peso 1 — o Nome habita todo canto
 86177      não-trivial, mesmo quando o todo pesa ⊤. -/
 86178  theorem semifinite_trace_is_semifinite (S : Submodule K V) (hS : S ≠ ⊥) :
 86179      ∃ T : Submodule K V, T ≤ S ∧ T ≠ ⊥ ∧ (semifiniteDimTrace K V).tau T = 1 := by
 86180    obtain ⟨x, hxS, hx0⟩ := (Submodule.ne_bot_iff S).mp hS
 86181    refine ⟨K ∙ x, ?_, ?_, semifinite_trace_atom K x hx0⟩
 86182    · exact (Submodule.span_singleton_le_iff_mem x S).mpr hxS
 86183    · intro h
 86184      exact hx0 (Submodule.span_singleton_eq_bot.mp h)
 86185  
 86186  /-- [KERNEL] ★ em dimensão INFINITA o todo pesa ⊤ — a semifinitude deixa
 86187      de ser finitude: o território II_∞ no nível do reticulado. -/
 86188  theorem semifinite_trace_top_infinite (hV : ¬FiniteDimensional K V) :
 86189      (semifiniteDimTrace K V).tau ⊤ = ⊤ := by
 86190    have htop : ¬FiniteDimensional K (⊤ : Submodule K V) := by
 86191      intro h
 86192      haveI := h
 86193      exact hV (Submodule.topEquiv.finiteDimensional)
 86194    show dimOrTop K (⊤ : Submodule K V) = ⊤
 86195    exact dimOrTop_of_infinite K htop
 86196  
 86197  /-- [KERNEL] ★★ A REFUTAÇÃO DO GLOBAL COMO TEOREMA: em ∞-dim NÃO existe
 86198      certificado com gap = ⊤ (peso finito no todo é impossível) — o gap
 86199      LOCAL do v64 (Resposta 8) é a ÚNICA porta; a correção da parede era
 86200      necessidade, não escolha. -/
 86201  theorem global_gap_impossible_infinite_dim (hV : ¬FiniteDimensional K V) :
 86202      ¬((semifiniteDimTrace K V).tau ⊤ < ⊤) := by
 86203    rw [semifinite_trace_top_infinite K hV]
 86204    exact lt_irrefl ⊤
 86205  
 86206  /-- [DATA] o pacote de gap LOCAL em dimensão qualquer: kernel não-trivial
 86207      sob um gap de dimensão FINITA. -/
 86208  def infiniteDimLocalGapPackage (kr gp : Submodule K V)
 86209      (hker : kr ≠ ⊥) (hle : kr ≤ gp) (hgp : FiniteDimensional K gp) :
 86210      BreuerGapData (Submodule K V) (semifiniteDimTrace K V) where
 86211    ker := kr
 86212    gap := gp
 86213    ker_le_gap := hle
 86214    gap_finite := by
````
