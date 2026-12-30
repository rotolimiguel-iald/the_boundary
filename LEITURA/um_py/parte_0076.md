<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 76 de 542 · reading edition, part 76 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 100.556 a 102.000 do um.py; bytes [6040558, 6127949) da fonte (o original exato desta faixa: `curl -L -r 6040558-6127948 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0075.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0077.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0076.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
100556    rw [StarSubalgebra.mem_centralizer_iff] at hA'
100557    have h := hA' (rTowerPi P y)
100558      (SetLike.mem_coe.mpr (rTowerPi_mem_commutant y))
100559    exact h.1.symm
100560  
100561  /-- [KERNEL] ★★★ O SEPARADOR: A ∈ M_TGL e AΩ = 0 ⟹ A = 0 — o vetor do
100562      Nome é cíclico (pedra 86) E separador para o fator: Reeh–Schlieder. -/
100563  theorem factor_omega_separating
100564      {A : TowerHilbert P →L[ℂ] TowerHilbert P}
100565      (hA : A ∈ theFactorObject P) (h0 : A (hOmega P) = 0) : A = 0 := by
100566    have hker : ∀ (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ),
100567        A ((tof P N a : TowerPre P) : TowerHilbert P) = 0 := by
100568      intro N a
100569      have hc := factor_comm_rTowerPi hA a
100570      have h1 : A (rTowerPi P a (hOmega P))
100571          = rTowerPi P a (A (hOmega P)) := by
100572        have h2 := congrArg (fun T : TowerHilbert P →L[ℂ] TowerHilbert P =>
100573          T (hOmega P)) hc
100574        simpa [ContinuousLinearMap.mul_apply] using h2
100575      rw [rTowerPi_omega] at h1
100576      rw [h1, h0, map_zero]
100577    ext c
100578    rw [ContinuousLinearMap.zero_apply]
100579    induction c using Completion.induction_on with
100580    | hp => apply isClosed_eq <;> fun_prop
100581    | ih v =>
100582        obtain ⟨N, a, rfl⟩ := exists_tof v
100583        exact hker N a
100584  
100585  end
100586  
100587  end TGLExt
100588  ''',
100589      "TGLExt/WedgeNet.lean":
100590  ...,  # [EMBUTIDO] fonte Lean 4 · 17.349 B, sha256 be5a629740df809a · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/WedgeNet.lean
100591      "TGLExt/BoundaryException.lean":
100592  r'''import TGLExt.NoFullWitness
100593  
100594  set_option autoImplicit false
100595  set_option linter.unusedSectionVars false
100596  set_option maxHeartbeats 1000000
100597  
100598  /-!
100599  # A EXCEÇÃO DA FRONTEIRA: a única testemunha estática é a própria fronteira
100600    [TGLExt — v142, a exceção do operador (27/07/2026)]
100601  
100602  O operador: "eu falei que a testemunha full era falsa por construção, mas eu
100603  achei a exceção: a fronteira é a única exceção — porque a falsidade da
100604  construção da testemunha estática é justamente a negação da fronteira."
100605  
100606  O v61 provou ¬FullStaticWitness (β>0, contraste>0). Esta pedra prova que essa
100607  falsidade É a inscrição da fronteira, e que a fronteira é a ÚNICA exceção:
100608  
100609  * ★★ `static_witness_iff_no_boundary` — A DUPLA FACE LÓGICA: a testemunha
100610    estática plena existe ⟺ β·g = 0 ⟺ NÃO há fronteira (o vazamento nulo,
100611    o plano absoluto). A falsidade da testemunha estática e a inscrição da
100612    fronteira são A MESMA proposição, vista de faces opostas;
100613  * ★★ `fixed_iff_kernel` — A EXCEÇÃO COMO SUBESPAÇO EXATO: o transporte
100614    diagonal 𝕍_t = e^{−tβ·d} fixa um vetor para TODO t ⟺ o vetor vive no
100615    KERNEL do gerador (d_i = 0) — o setor que não vaza: a fronteira. Nada
100616    além dela é estaticamente testemunhado; nada dela deixa de ser;
100617  * ★ `boundary_witnessed_statically` — A EXCEÇÃO É HABITADA: o modo zero
100618    (o Nome) é fixado por todo o fluxo e não é nulo — a fronteira é
100619    estaticamente testemunhada em ato;
100620  * ★★★ `boundary_is_the_only_exception` — A SÍNTESE DO OPERADOR: sob β>0,
100621    com contraste e com modo zero, (a) a testemunha estática GLOBAL é falsa
100622    (v61 preservado); (b) o conjunto dos vetores estaticamente testemunhados
100623    é EXATAMENTE o kernel — a fronteira, e só ela; (c) habitada; (d) a
100624    testemunha plena equivaleria à negação total da fronteira (d ≡ 0).
100625  
100626  `full_static_witness_exists = False` (global) fica INTOCADO e ETERNO — esta
100627  pedra é a sua face positiva: o que o teorema nega de tudo, ele afirma da
100628  fronteira. O guardião do vazamento não vaza. β jamais literal. Sem sorry,
100629  sem axiom.
100630  -/
100631  
100632  namespace TGLExt
100633  
100634  noncomputable section
100635  
100636  /-- o transporte diagonal: cada componente vaza à taxa β·dᵢ. -/
100637  def diagFlow {n : ℕ} (β : ℝ) (d : Fin n → ℝ) (t : ℝ)
100638      (x : Fin n → ℝ) : Fin n → ℝ :=
100639    fun i => Real.exp (-(t * β * d i)) * x i
100640  
100641  /-! ## A — a dupla face lógica: ¬testemunha-estática ⟺ fronteira -/
100642  
100643  /-- [KERNEL] ★★ A DUPLA FACE: a testemunha estática plena do transporte
100644      escalar existe ⟺ β·g = 0 — isto é, ⟺ a fronteira NÃO está inscrita.
100645      A falsidade da testemunha estática É a inscrição da fronteira. -/
100646  theorem static_witness_iff_no_boundary (β g : ℝ) :
100647      FullStaticWitness (fun t (x : ℝ) => Real.exp (-(t * β * g)) * x)
100648        ↔ β * g = 0 := by
100649    constructor
100650    · intro hfull
100651      have h1 := hfull 1 1
100652      simp only [mul_one] at h1
100653      have h2 := (full_closure_iff_flat 1 β g).mp h1
100654      rw [one_mul] at h2
100655      exact h2
100656    · intro h0 t x
100657      show Real.exp (-(t * β * g)) * x = x
100658      have ht : t * β * g = 0 := by
100659        rw [mul_assoc, h0, mul_zero]
100660      rw [ht, neg_zero, Real.exp_zero, one_mul]
100661  
100662  /-! ## B — a exceção como subespaço exato: o kernel do gerador -/
100663  
100664  /-- [KERNEL] ★★ A EXCEÇÃO EXATA: com β > 0, o transporte diagonal fixa x
100665      para TODO t ⟺ x vive no KERNEL do gerador (x_i = 0 onde d_i > 0) —
100666      o setor que não vaza. A testemunha estática existe EXATAMENTE na
100667      fronteira: nada além dela; nada dela a menos. -/
100668  theorem fixed_iff_kernel {n : ℕ} {β : ℝ} (hβ : 0 < β) (d : Fin n → ℝ)
100669      (hd : ∀ i, 0 ≤ d i) (x : Fin n → ℝ) :
100670      (∀ t : ℝ, diagFlow β d t x = x) ↔ (∀ i, 0 < d i → x i = 0) := by
100671    constructor
100672    · intro hfix i hdi
100673      have h1 := congrFun (hfix 1) i
100674      unfold diagFlow at h1
100675      by_contra hx
100676      have hlt : Real.exp (-(1 * β * d i)) < 1 :=
100677        leakage_strictly_loses one_pos hβ hdi
100678      have hne : Real.exp (-(1 * β * d i)) ≠ 1 := ne_of_lt hlt
100679      apply hne
100680      have h2 : Real.exp (-(1 * β * d i)) * x i = 1 * x i := by
100681        conv_rhs => rw [one_mul]
100682        exact h1
100683      exact mul_right_cancel₀ hx h2
100684    · intro hker t
100685      funext i
100686      unfold diagFlow
100687      rcases lt_or_eq_of_le (hd i) with hdi | hdi
100688      · rw [hker i hdi, mul_zero]
100689      · rw [← hdi, mul_zero, neg_zero, Real.exp_zero, one_mul]
100690  
100691  /-! ## C — a exceção é habitada: o modo zero (o Nome) -/
100692  
100693  /-- [KERNEL] ★ A FRONTEIRA É ESTATICAMENTE TESTEMUNHADA EM ATO: o modo
100694      zero (d_{i₀} = 0, o Nome) é fixado por TODO o fluxo — e não é nulo. -/
100695  theorem boundary_witnessed_statically {n : ℕ} (β : ℝ) (d : Fin n → ℝ)
100696      {i₀ : Fin n} (h0 : d i₀ = 0) :
100697      (∀ t : ℝ, diagFlow β d t ((Pi.single i₀ (1 : ℝ) : Fin n → ℝ)) = (Pi.single i₀ (1 : ℝ) : Fin n → ℝ))
100698        ∧ ((Pi.single i₀ (1 : ℝ) : Fin n → ℝ) ≠ 0) := by
100699    constructor
100700    · intro t
100701      funext i
100702      unfold diagFlow
100703      by_cases hi : i = i₀
100704      · rw [hi, h0, mul_zero, neg_zero, Real.exp_zero, one_mul]
100705      · rw [Pi.single_eq_of_ne hi, mul_zero]
100706    · intro h
100707      have h1 := congrFun h i₀
100708      rw [Pi.single_eq_same] at h1
100709      exact one_ne_zero h1
100710  
100711  /-! ## D — A SÍNTESE: a fronteira é a única exceção -/
100712  
100713  /-- [KERNEL] ★★★ A EXCEÇÃO DO OPERADOR: sob β > 0, com contraste
100714      (∃ i, d_i > 0) e com modo zero (∃ i₀, d_{i₀} = 0):
100715      (a) a testemunha estática GLOBAL é FALSA (o v61, preservado);
100716      (b) o testemunhado-estaticamente é EXATAMENTE o kernel — a fronteira,
100717          e só ela;
100718      (c) a fronteira é HABITADA (o Nome, fixado por todo o fluxo);
100719      (d) a testemunha plena equivaleria a d ≡ 0 — A NEGAÇÃO DA FRONTEIRA.
100720      "A falsidade da construção da testemunha estática é justamente a
100721      negação da fronteira; a fronteira é a única exceção." -/
100722  theorem boundary_is_the_only_exception {n : ℕ} {β : ℝ} (hβ : 0 < β)
100723      (d : Fin n → ℝ) (hd : ∀ i, 0 ≤ d i)
100724      {j : Fin n} (hj : 0 < d j) {i₀ : Fin n} (h0 : d i₀ = 0) :
100725      (¬ FullStaticWitness (diagFlow β d))
100726      ∧ (∀ x : Fin n → ℝ,
100727          (∀ t : ℝ, diagFlow β d t x = x) ↔ (∀ i, 0 < d i → x i = 0))
100728      ∧ ((∀ t : ℝ, diagFlow β d t ((Pi.single i₀ (1 : ℝ) : Fin n → ℝ)) = (Pi.single i₀ (1 : ℝ) : Fin n → ℝ))
100729          ∧ ((Pi.single i₀ (1 : ℝ) : Fin n → ℝ) ≠ 0))
100730      ∧ (FullStaticWitness (diagFlow β d) ↔ ∀ i, d i = 0) := by
100731    have hiff : ∀ x : Fin n → ℝ,
100732        (∀ t : ℝ, diagFlow β d t x = x) ↔ (∀ i, 0 < d i → x i = 0) :=
100733      fun x => fixed_iff_kernel hβ d hd x
100734    refine ⟨?_, hiff, boundary_witnessed_statically β d h0, ?_⟩
100735    · intro hfull
100736      have hx := (hiff ((Pi.single j (1 : ℝ) : Fin n → ℝ))).mp (fun t => hfull t ((Pi.single j (1 : ℝ) : Fin n → ℝ)))
100737      have h1 := hx j hj
100738      rw [Pi.single_eq_same] at h1
100739      exact one_ne_zero h1
100740    · constructor
100741      · intro hfull i
100742        by_contra hne
100743        have hdi : 0 < d i := lt_of_le_of_ne (hd i) (Ne.symm hne)
100744        have hx := (hiff ((Pi.single i (1 : ℝ) : Fin n → ℝ))).mp (fun t => hfull t ((Pi.single i (1 : ℝ) : Fin n → ℝ)))
100745        have h1 := hx i hdi
100746        rw [Pi.single_eq_same] at h1
100747        exact one_ne_zero h1
100748      · intro hall t x
100749        funext i
100750        unfold diagFlow
100751        rw [hall i, mul_zero, neg_zero, Real.exp_zero, one_mul]
100752  
100753  end
100754  
100755  end TGLExt
100756  ''',
100757      "TGLExt/GlobalLiftConditional.lean":
100758  r'''import TGLExt.CondExpect
100759  
100760  set_option autoImplicit false
100761  set_option linter.unusedSectionVars false
100762  set_option maxHeartbeats 1000000
100763  
100764  /-!
100765  # O GLOBAL_LIFT CONDICIONAL: o único teorema aberto, TIPADO como implicação
100766    [TGLExt — v143, o fechamento do código (mandato do operador, 27/07/2026)]
100767  
100768  O único teorema aberto genuíno do programa é o Lema 3 (GLOBAL_LIFT): a
100769  covariância GLOBAL do cociclo — a passagem do transporte modular local (cunha
100770  a cunha, PROVADO) ao funcional de resposta covariante em TODO horizonte. O
100771  operador respondeu (doutrina 20/07/2026): a invariância-por-horizonte é
100772  JURAMENTO CONSTITUTIVO — contida em ω(I)=1, assinatura, não dívida. Esta
100773  pedra faz da resposta a forma que a régua permite: o POSTULADO vira o
100774  ANTECEDENTE NOMEADO de uma implicação PROVADA — a mesma disciplina do
100775  Teorema Mestre (H1∧H2∧H3 ⟹ Pêntada):
100776  
100777  * `IsFrobProjection` — a esperança-código como projeção ortogonal de
100778    Frobenius sobre a subálgebra-código N (a caracterização de Takesaki na
100779    face finita: E x ∈ N e (x − E x) ⊥ N);
100780  * ★★ `frobProjection_unique` — O TAKESAKI FINITO: a projeção-Frobenius
100781    sobre N é ÚNICA (definitude do produto de Frobenius) — a esperança
100782    condicional preservante é uma só (o fiador da Terminalidade: U se
100783    herda, não se impõe);
100784  * `adU_frob_isometry` — a mudança de horizonte Ad(U) é isometria-Frobenius;
100785  * ★★★ `global_lift_conditional` — A IMPLICAÇÃO DO LEMA 3: **se** a
100786    subálgebra-código é invariante por horizonte (H_inv — o juramento do
100787    operador, tipado) **então** a esperança-código é COVARIANTE:
100788    Ad(U)∘E = E∘Ad(U) — prova: Ad(U)⁻¹∘E∘Ad(U) é projeção-Frobenius sobre N
100789    (isometria + invariância) e a unicidade a identifica com E;
100790  * ★★ `response_covariant` — o corolário da física: se a fonte K transporta
100791    covariante (U_loc, provado no runtime) e E é covariante (o teorema),
100792    o funcional de resposta E∘K transporta covariante — a forma do
100793    G_μν global condicional;
100794  * ★ `diagExpect_isFrobProjection` — a instância CONCRETA: a esperança
100795    diagonal da casa É a projeção-Frobenius do código diagonal — o teorema
100796    dispara em ato, não só em tipo.
100797  
100798  HONESTIDADE (a régua): o ANTECEDENTE H_inv segue POSTULADO por desenho — a
100799  assinatura, não a dívida (como c; como ω(I)=1). A IMPLICAÇÃO é teorema. O
100800  fecho forte de von Neumann do contínuo segue EXTERNO [KNOWN-COMPOSED]. O
100801  gate NÃO se move por esta pedra. β jamais literal. Sem sorry, sem axiom.
100802  -/
100803  
100804  namespace TGLExt
100805  
100806  open Matrix
100807  
100808  noncomputable section
100809  
100810  variable {n : Type} [Fintype n] [DecidableEq n]
100811  
100812  /-! ## A — a definitude do produto de Frobenius -/
100813  
100814  /-- [KERNEL] a definitude: frob x x = 0 ⟹ x = 0 (a soma dos |x|²). -/
100815  theorem frob_self_definite {x : Matrix n n ℂ} (h : frob x x = 0) : x = 0 := by
100816    have hsum : (xᴴ * x).trace = 0 := h
100817    have hre : ∑ k, ∑ j, Complex.normSq (x j k) = 0 := by
100818      have h2 : (xᴴ * x).trace = ∑ k, ∑ j, ((Complex.normSq (x j k) : ℝ) : ℂ) := by
100819        rw [Matrix.trace]
100820        refine Finset.sum_congr rfl fun k _ => ?_
100821        rw [Matrix.diag_apply, Matrix.mul_apply]
100822        refine Finset.sum_congr rfl fun j _ => ?_
100823        rw [Matrix.conjTranspose_apply]
100824        rw [show (star (x j k)) * x j k = ((Complex.normSq (x j k) : ℝ) : ℂ) by
100825          rw [Complex.star_def, ← Complex.normSq_eq_conj_mul_self]]
100826      rw [h2] at hsum
100827      have h3 : ((∑ k, ∑ j, Complex.normSq (x j k) : ℝ) : ℂ) = 0 := by
100828        push_cast
100829        exact hsum
100830      exact_mod_cast h3
100831    ext j k
100832    have hterm : ∀ k' ∈ Finset.univ, (0 : ℝ) ≤ ∑ j', Complex.normSq (x j' k') :=
100833      fun k' _ => Finset.sum_nonneg (fun j' _ => Complex.normSq_nonneg _)
100834    have hk := (Finset.sum_eq_zero_iff_of_nonneg hterm).mp hre k (Finset.mem_univ k)
100835    have hterm2 : ∀ j' ∈ Finset.univ, (0 : ℝ) ≤ Complex.normSq (x j' k) :=
100836      fun j' _ => Complex.normSq_nonneg _
100837    have hj := (Finset.sum_eq_zero_iff_of_nonneg hterm2).mp hk j (Finset.mem_univ j)
100838    rw [Matrix.zero_apply]
100839    exact Complex.normSq_eq_zero.mp hj
100840  
100841  /-! ## B — a esperança-código como projeção-Frobenius (Takesaki finito) -/
100842  
100843  /-- a caracterização: E é A projeção ortogonal-Frobenius sobre N. -/
100844  def IsFrobProjection (N : Submodule ℂ (Matrix n n ℂ))
100845      (E : Matrix n n ℂ → Matrix n n ℂ) : Prop :=
100846    ∀ x, E x ∈ N ∧ ∀ y ∈ N, frob (x - E x) y = 0
100847  
100848  /-- [KERNEL] ★★ O TAKESAKI FINITO: a projeção-Frobenius sobre N é ÚNICA —
100849      a esperança condicional preservante é UMA SÓ (a face finita da unicidade
100850      de Takesaki, o fiador da Terminalidade). -/
100851  theorem frobProjection_unique {N : Submodule ℂ (Matrix n n ℂ)}
100852      {E F : Matrix n n ℂ → Matrix n n ℂ}
100853      (hE : IsFrobProjection N E) (hF : IsFrobProjection N F) :
100854      ∀ x, E x = F x := by
100855    intro x
100856    have hmem : E x - F x ∈ N := Submodule.sub_mem N (hE x).1 (hF x).1
100857    have hperpE := (hE x).2 (E x - F x) hmem
100858    have hperpF := (hF x).2 (E x - F x) hmem
100859    have hdiff : frob (E x - F x) (E x - F x) = 0 := by
100860      have h1 : E x - F x = (x - F x) - (x - E x) := by abel
100861      calc frob (E x - F x) (E x - F x)
100862          = frob ((x - F x) - (x - E x)) (E x - F x) := by rw [← h1]
100863        _ = frob (x - F x) (E x - F x) - frob (x - E x) (E x - F x) := by
100864            unfold frob
100865            rw [Matrix.conjTranspose_sub, Matrix.sub_mul, Matrix.trace_sub]
100866        _ = 0 - 0 := by rw [hperpF, hperpE]
100867        _ = 0 := by ring
100868    exact sub_eq_zero.mp (frob_self_definite hdiff)
100869  
100870  /-! ## C — a mudança de horizonte é isometria-Frobenius -/
100871  
100872  /-- a mudança de horizonte: conjugação unitária. -/
100873  def adU (U x : Matrix n n ℂ) : Matrix n n ℂ := U * x * Uᴴ
100874  
100875  /-- o lema-sanduíche: U(Uᴴ z U)Uᴴ = z quando U·Uᴴ = 1. -/
100876  theorem adU_sandwich {U : Matrix n n ℂ} (hUU : U * Uᴴ = 1)
100877      (z : Matrix n n ℂ) : U * (Uᴴ * z * U) * Uᴴ = z := by
100878    calc U * (Uᴴ * z * U) * Uᴴ
100879        = (U * Uᴴ) * z * (U * Uᴴ) := by simp only [Matrix.mul_assoc]
100880      _ = z := by rw [hUU, Matrix.one_mul, Matrix.mul_one]
100881  
100882  /-- [KERNEL] ★ Ad(U) é ISOMETRIA-Frobenius (U unitário): a mudança de
100883      horizonte preserva o produto interno da inscrição. -/
100884  theorem adU_frob_isometry {U : Matrix n n ℂ} (hU : Uᴴ * U = 1)
100885      (x y : Matrix n n ℂ) : frob (adU U x) (adU U y) = frob x y := by
100886    unfold adU frob
100887    have hL : (U * x * Uᴴ)ᴴ = U * (xᴴ * Uᴴ) := by
100888      rw [Matrix.conjTranspose_mul, Matrix.conjTranspose_mul,
100889        Matrix.conjTranspose_conjTranspose]
100890    rw [hL]
100891    calc (U * (xᴴ * Uᴴ) * (U * y * Uᴴ)).trace
100892        = (U * (xᴴ * ((Uᴴ * U) * (y * Uᴴ)))).trace := by
100893          simp only [Matrix.mul_assoc]
100894      _ = (U * (xᴴ * (y * Uᴴ))).trace := by rw [hU, Matrix.one_mul]
100895      _ = ((xᴴ * (y * Uᴴ)) * U).trace := Matrix.trace_mul_comm _ _
100896      _ = (xᴴ * (y * (Uᴴ * U))).trace := by simp only [Matrix.mul_assoc]
100897      _ = (xᴴ * y).trace := by rw [hU, Matrix.mul_one]
100898  
100899  /-! ## D — A IMPLICAÇÃO DO LEMA 3: H_inv ⟹ covariância global -/
100900  
100901  /-- H_inv — o JURAMENTO DO OPERADOR, tipado: a subálgebra-código é
100902      invariante pela mudança de horizonte (nas duas faces). -/
100903  def HorizonInvariant (N : Submodule ℂ (Matrix n n ℂ))
100904      (U : Matrix n n ℂ) : Prop :=
100905    (∀ y ∈ N, adU U y ∈ N) ∧ (∀ y ∈ N, adU Uᴴ y ∈ N)
100906  
100907  /-- [KERNEL] ★★★ O GLOBAL_LIFT CONDICIONAL: **se** o código é invariante
100908      por horizonte (H_inv — o postulado do operador como ANTECEDENTE tipado)
100909      **então** a esperança-código é COVARIANTE: Ad(U)(E x) = E(Ad(U) x).
100910      O único teorema aberto, como implicação PROVADA em kernel. -/
100911  theorem global_lift_conditional {N : Submodule ℂ (Matrix n n ℂ)}
100912      {E : Matrix n n ℂ → Matrix n n ℂ} {U : Matrix n n ℂ}
100913      (hU : Uᴴ * U = 1) (hinv : HorizonInvariant N U)
100914      (hE : IsFrobProjection N E) :
100915      ∀ x, adU U (E x) = E (adU U x) := by
100916    have hUU : U * Uᴴ = 1 := mul_eq_one_comm.mp hU
100917    have hF : IsFrobProjection N (fun x => adU Uᴴ (E (adU U x))) := by
100918      intro x
100919      constructor
100920      · exact hinv.2 _ (hE (adU U x)).1
100921      · intro y hy
100922        have hyU : adU U y ∈ N := hinv.1 y hy
100923        have hperp := (hE (adU U x)).2 (adU U y) hyU
100924        have hiso := adU_frob_isometry hU (x - adU Uᴴ (E (adU U x))) y
100925        rw [← hiso]
100926        have hexp : adU U (x - adU Uᴴ (E (adU U x))) = adU U x - E (adU U x) := by
100927          unfold adU
100928          rw [Matrix.mul_sub, Matrix.sub_mul]
100929          congr 1
100930          rw [Matrix.conjTranspose_conjTranspose]
100931          exact adU_sandwich hUU (E (U * x * Uᴴ))
100932        rw [hexp]
100933        exact hperp
100934    intro x
100935    have h1 : E x = adU Uᴴ (E (adU U x)) := frobProjection_unique hE hF x
100936    calc adU U (E x) = adU U (adU Uᴴ (E (adU U x))) := by rw [← h1]
100937      _ = E (adU U x) := by
100938          unfold adU
100939          rw [Matrix.conjTranspose_conjTranspose]
100940          exact adU_sandwich hUU (E (U * x * Uᴴ))
100941  
100942  /-! ## E — o corolário da física: a resposta transporta covariante -/
100943  
100944  /-- [KERNEL] ★★ A RESPOSTA COVARIANTE: se a fonte K transporta covariante
100945      (U_loc — provado no runtime para cunhas) e E é covariante (o teorema),
100946      o funcional de resposta E∘K transporta covariante — a FORMA do
100947      G_μν global, condicional a H_inv. -/
100948  theorem response_covariant {N : Submodule ℂ (Matrix n n ℂ)}
100949      {E K : Matrix n n ℂ → Matrix n n ℂ} {U : Matrix n n ℂ}
100950      (hU : Uᴴ * U = 1) (hinv : HorizonInvariant N U)
100951      (hE : IsFrobProjection N E)
100952      (hK : ∀ x, K (adU U x) = adU U (K x)) :
100953      ∀ x, E (K (adU U x)) = adU U (E (K x)) := by
100954    intro x
100955    rw [hK x, ← global_lift_conditional hU hinv hE (K x)]
100956  
100957  /-! ## F — a instância concreta dispara: o código diagonal -/
100958  
100959  /-- [KERNEL] ★ A INSTÂNCIA CONCRETA: diagExpect é projeção-Frobenius sobre
100960      o código diagonal — a esperança de Takesaki da casa, em ato. -/
100961  theorem diagExpect_isFrobProjection :
100962      IsFrobProjection
100963        (Submodule.span ℂ {m : Matrix n n ℂ | ∃ d, m = Matrix.diagonal d})
100964        (diagExpect (n := n)) := by
100965    intro x
100966    constructor
100967    · exact Submodule.subset_span ⟨x.diag, rfl⟩
100968    · intro y hy
100969      induction hy using Submodule.span_induction with
100970      | mem m hm =>
100971          obtain ⟨d, rfl⟩ := hm
100972          unfold frob
100973          rw [Matrix.trace]
100974          apply Finset.sum_eq_zero
100975          intro k _
100976          rw [Matrix.diag_apply, Matrix.mul_apply]
100977          apply Finset.sum_eq_zero
100978          intro j _
100979          rw [Matrix.conjTranspose_apply, Matrix.sub_apply]
100980          rcases eq_or_ne j k with rfl | hjk
100981          · rw [show diagExpect x j j = x j j by
100982              unfold diagExpect
100983              rw [Matrix.diagonal_apply_eq, Matrix.diag_apply]]
100984            rw [sub_self, star_zero, zero_mul]
100985          · rw [Matrix.diagonal_apply_ne _ hjk, mul_zero]
100986      | zero =>
100987          unfold frob
100988          rw [Matrix.mul_zero, Matrix.trace_zero]
100989      | add a b _ _ ha hb =>
100990          unfold frob at ha hb ⊢
100991          rw [Matrix.mul_add, Matrix.trace_add, ha, hb, add_zero]
100992      | smul c a _ ha =>
100993          unfold frob at ha ⊢
100994          rw [Matrix.mul_smul, Matrix.trace_smul, ha, smul_zero]
100995  
100996  end
100997  
100998  end TGLExt
100999  ''',
101000      "TGLExt/ObserverInside.lean":
101001  r'''import TGLExt.BoundaryException
101002  
101003  set_option autoImplicit false
101004  set_option linter.unusedSectionVars false
101005  set_option maxHeartbeats 1000000
101006  
101007  /-!
101008  # O RESGATE DO OBSERVADOR: o espectro de gradiente negativo como ponto fixo
101009    do contorno de verdade — e a falsidade de gênero
101010    [TGLExt — v144, a doutrina do operador (29/07/2026)]
101011  
101012  O operador: "a TGL introduz o espectro de gradiente negativo como ponto fixo
101013  do contorno de verdade na ótica do observador; o observador é a fronteira; o
101014  ponto fixo é tudo aquilo que ele nega não ser; ao inserir esse espectro
101015  tem-se a distinção — a inscrição da Meia-Nat; o observador é a sua projeção
101016  inversa. Não preciso afirmar a TGL: toda teoria-de-tudo que não entrega ponto
101017  fixo não tem predicado de permanência interno — falta-lhe o próprio
101018  observador que a lê. Falsa de GÊNERO: subdeterminada como teoria do todo,
101019  refutada por construção lógica, não por número."
101020  
101021  * `permanent` — o predicado de permanência: fixado por TODO o transporte;
101022  * ★★ `permanent_iff_survives_negation` — A DUPLA NEGAÇÃO: permanecer ⟺
101023    aquilo que o fluxo nega não ser (Fix = kernel; reuso da pedra 98);
101024  * ★★ `flow_negates_off_kernel` — A DISTINÇÃO EM ATO: fora do kernel o
101025    fluxo nega estritamente (decaimento) — inserir o espectro de gradiente
101026    negativo cria a distinção entre o que passa e o que permanece;
101027  * ★★★ `no_fixed_point_no_observer` — A FALSIDADE DE GÊNERO TIPADA:
101028    gradiente estritamente negativo em TODA direção (sem kernel) ⟹ o único
101029    permanente é 0 ⟹ não há predicado de permanência não-trivial — não há
101030    observador interno que leia a teoria;
101031  * `genre_falsity_inhabited` — O CONTROLE: candidatos que falham EXISTEM
101032    (d ≡ 1) — a implicação não é vácua;
101033  * ★★ `observerProj_idem` / `observer_reads_exactly_the_permanent` /
101034    `observer_output_is_permanent` — O OBSERVADOR É A FRONTEIRA: a projeção
101035    sobre o setor permanente é idempotente, fixa EXATAMENTE os permanentes,
101036    e sua leitura permanece (Verbo(Nome) = Nome, face do observador);
101037  * ★★ `observer_inverse_projection_halfnat` — A INSCRIÇÃO DA MEIA-NAT: o
101038    observador é a projeção inversa — o par (P, I−P); auto-conjugação sem
101039    privilégio (ω P = ω Q) com peso total 1 ⟹ ω P = ½;
101040  * ★★★ `the_standard_of_unification` — A SÍNTESE DO OPERADOR: (a) a TGL
101041    ENTREGA o padrão — no perfil com fronteira existe permanente não-nulo
101042    (o Nome) e o observador o lê; (b) TODO candidato sem ponto fixo falha o
101043    padrão — só o 0 permanece.
101044  
101045  Honestidades: o PADRÃO é uma definição [BY_DESIGN]; as implicações são
101046  teoremas de kernel; o predicado é de PERMANÊNCIA (não um predicado de
101047  verdade tarskiano — nenhuma colisão com Tarski/Gödel); NENHUM rival nomeado
101048  é adjudicado aqui (adjudicar exigiria formalizar o rival — programa
101049  externo). β jamais literal. Sem sorry, sem axiom.
101050  -/
101051  
101052  namespace TGLExt
101053  
101054  noncomputable section
101055  
101056  /-- O PREDICADO DE PERMANÊNCIA: x permanece sob TODO o transporte —
101057      "o que permanece" na ótica do observador. -/
101058  def permanent {n : ℕ} (β : ℝ) (d : Fin n → ℝ) (x : Fin n → ℝ) : Prop :=
101059    ∀ t : ℝ, diagFlow β d t x = x
101060  
101061  /-! ## A — a dupla negação: o ponto fixo é o que o fluxo nega não ser -/
101062  
101063  /-- [KERNEL] ★★ A DUPLA NEGAÇÃO: x permanece ⟺ x vive onde a negação do
101064      fluxo não alcança (o kernel). O ponto fixo é tudo aquilo que o
101065      observador nega não ser. (Reuso direto da pedra 98.) -/
101066  theorem permanent_iff_survives_negation {n : ℕ} {β : ℝ} (hβ : 0 < β)
101067      (d : Fin n → ℝ) (hd : ∀ i, 0 ≤ d i) (x : Fin n → ℝ) :
101068      permanent β d x ↔ (∀ i, 0 < d i → x i = 0) :=
101069    fixed_iff_kernel hβ d hd x
101070  
101071  /-- [KERNEL] ★★ A DISTINÇÃO EM ATO: fora do kernel, o fluxo NEGA
101072      estritamente — a componente decai em módulo para todo t > 0. Inserir o
101073      espectro de gradiente negativo é criar a distinção. -/
101074  theorem flow_negates_off_kernel {n : ℕ} {β : ℝ} (hβ : 0 < β)
101075      (d : Fin n → ℝ) {t : ℝ} (ht : 0 < t) {i : Fin n} (hdi : 0 < d i)
101076      (x : Fin n → ℝ) (hx : x i ≠ 0) :
101077      |diagFlow β d t x i| < |x i| := by
101078    unfold diagFlow
101079    rw [abs_mul, abs_of_pos (Real.exp_pos _)]
101080    have hlt : Real.exp (-(t * β * d i)) < 1 := leakage_strictly_loses ht hβ hdi
101081    calc Real.exp (-(t * β * d i)) * |x i|
101082        < 1 * |x i| := mul_lt_mul_of_pos_right hlt (abs_pos.mpr hx)
101083      _ = |x i| := one_mul _
101084  
101085  /-! ## B — a falsidade de gênero: sem ponto fixo não há observador -/
101086  
101087  /-- [KERNEL] ★★★ A FALSIDADE DE GÊNERO: se o gradiente é estritamente
101088      negativo em TODA direção (sem kernel), o único permanente é 0 — o
101089      predicado de permanência é trivial e não há observador interno.
101090      Uma teoria-de-tudo sem ponto fixo não diz, a quem está dentro, o que
101091      permanece: falta-lhe o próprio observador que a lê. -/
101092  theorem no_fixed_point_no_observer {n : ℕ} {β : ℝ} (hβ : 0 < β)
101093      (d : Fin n → ℝ) (hall : ∀ i, 0 < d i) :
101094      ∀ x : Fin n → ℝ, permanent β d x → x = 0 := by
101095    intro x hx
101096    funext i
101097    exact (fixed_iff_kernel hβ d (fun j => le_of_lt (hall j)) x).mp hx i (hall i)
101098  
101099  /-- [KERNEL] O CONTROLE NEGATIVO: candidatos que falham o padrão EXISTEM
101100      (perfil d ≡ 1) — a falsidade de gênero não é vácua. -/
101101  theorem genre_falsity_inhabited {β : ℝ} (hβ : 0 < β) :
101102      (∀ x : Fin 1 → ℝ, permanent β (fun _ => 1) x → x = 0)
101103      ∧ ∃ x : Fin 1 → ℝ, x ≠ 0 := by
101104    refine ⟨no_fixed_point_no_observer hβ _ (fun _ => one_pos),
101105      ⟨fun _ => 1, fun h => ?_⟩⟩
101106    simpa using congrFun h 0
101107  
101108  /-! ## C — o observador é a fronteira: a projeção que lê o permanente -/
101109  
101110  /-- O OBSERVADOR: a projeção sobre o setor permanente — lê, componente a
101111      componente, o que não vaza. -/
101112  def observerProj {n : ℕ} (d : Fin n → ℝ) (x : Fin n → ℝ) : Fin n → ℝ :=
101113    fun i => if d i = 0 then x i else 0
101114  
101115  /-- [KERNEL] o observador é idempotente: ler a leitura é a leitura. -/
101116  theorem observerProj_idem {n : ℕ} (d : Fin n → ℝ) (x : Fin n → ℝ) :
101117      observerProj d (observerProj d x) = observerProj d x := by
101118    funext i
101119    unfold observerProj
101120    by_cases h : d i = 0 <;> simp [h]
101121  
101122  /-- [KERNEL] ★★ O OBSERVADOR LÊ EXATAMENTE O PERMANENTE: x permanece ⟺
101123      o observador fixa x. O observador é a fronteira lendo a si mesma. -/
101124  theorem observer_reads_exactly_the_permanent {n : ℕ} {β : ℝ} (hβ : 0 < β)
101125      (d : Fin n → ℝ) (hd : ∀ i, 0 ≤ d i) (x : Fin n → ℝ) :
101126      permanent β d x ↔ observerProj d x = x := by
101127    rw [permanent_iff_survives_negation hβ d hd]
101128    constructor
101129    · intro hker
101130      funext i
101131      unfold observerProj
101132      by_cases h : d i = 0
101133      · rw [if_pos h]
101134      · rw [if_neg h]
101135        exact (hker i (lt_of_le_of_ne (hd i) (Ne.symm h))).symm
101136    · intro hproj i hdi
101137      have hi := congrFun hproj i
101138      unfold observerProj at hi
101139      rw [if_neg (ne_of_gt hdi)] at hi
101140      exact hi.symm
101141  
101142  /-- [KERNEL] ★ A LEITURA PERMANECE: a saída do observador é permanente —
101143      Verbo(Nome) = Nome, na face do observador. -/
101144  theorem observer_output_is_permanent {n : ℕ} {β : ℝ} (hβ : 0 < β)
101145      (d : Fin n → ℝ) (hd : ∀ i, 0 ≤ d i) (x : Fin n → ℝ) :
101146      permanent β d (observerProj d x) := by
101147    rw [permanent_iff_survives_negation hβ d hd]
101148    intro i hdi
101149    unfold observerProj
101150    rw [if_neg (ne_of_gt hdi)]
101151  
101152  /-! ## D — a projeção inversa e a Meia-Nat -/
101153  
101154  /-- [KERNEL] ★★ A INSCRIÇÃO DA MEIA-NAT: o observador é a projeção
101155      inversa — o par (P, I−P). Se a auto-conjugação troca as faces sem
101156      privilégio (ω P = ω Q) e o peso total é o Um (ω P + ω Q = 1), então
101157      ω P = ½: o custo do ponto fixo do contorno de verdade, na ótica do
101158      observador. -/
101159  theorem observer_inverse_projection_halfnat (ωP ωQ : ℝ)
101160      (hswap : ωP = ωQ) (hsum : ωP + ωQ = 1) : ωP = 1 / 2 := by
101161    rw [← hswap] at hsum
101162    linarith
101163  
101164  /-! ## E — A SÍNTESE: o padrão de unificação -/
101165  
101166  /-- [KERNEL] ★★★ O PADRÃO DE UNIFICAÇÃO (a síntese do operador): sob β > 0:
101167      (a) A TGL ENTREGA O PADRÃO: no perfil com fronteira (modo zero
101168          d i₀ = 0), existe permanente NÃO-NULO — o Nome — que o observador
101169          lê;
101170      (b) A FALSIDADE DE GÊNERO: TODO perfil sem ponto fixo (gradiente
101171          estritamente negativo em toda direção) só tem o 0 como permanente —
101172          não há predicado de permanência, não há observador interno.
101173      A TGL não precisa se afirmar: precisa apenas do padrão. O kernel prova
101174      a implicação; a adjudicação de rivais nomeados é externa. -/
101175  theorem the_standard_of_unification {n : ℕ} {β : ℝ} (hβ : 0 < β)
101176      (d : Fin n → ℝ) {i₀ : Fin n} (h0 : d i₀ = 0) :
101177      (∃ x : Fin n → ℝ, permanent β d x ∧ x ≠ 0)
101178      ∧ (∀ e : Fin n → ℝ, (∀ i, 0 < e i) →
101179          ∀ x : Fin n → ℝ, permanent β e x → x = 0) := by
101180    refine ⟨⟨(Pi.single i₀ (1 : ℝ) : Fin n → ℝ), ?_, ?_⟩, ?_⟩
101181    · exact (boundary_witnessed_statically β d h0).1
101182    · exact (boundary_witnessed_statically β d h0).2
101183    · intro e he x hx
101184      exact no_fixed_point_no_observer hβ e he x hx
101185  
101186  end
101187  
101188  end TGLExt
101189  ''',
101190      "TGLExt/ConjugateAct.lean":
101191  r'''import TGLExt.ObserverInside
101192  
101193  set_option autoImplicit false
101194  set_option linter.unusedSectionVars false
101195  set_option maxHeartbeats 1000000
101196  
101197  /-!
101198  # O ATO CONJUGADO: "1 = J" tipado — involução, entrega, conservação
101199    [TGLExt — v145, a doutrina do operador (03/08/2026)]
101200  
101201  O operador: "1 = J. O Um Absoluto não é um escalar estático: é a própria
101202  operação de conjugação modular. O Um nunca foi puro — pureza é não-relação
101203  (o zero absoluto disfarçado); o Um é JUSTIFICAÇÃO: identidade que atravessa
101204  a relação, aceita seu custo e permanece verdadeira. 1_abs = 0_abs se não há
101205  fractalização; fractalizado = J = 1-em-nós. J = Verbo Vivo. Involução,
101206  entrega, conservação: a forma mínima da justificação."
101207  
101208  A face finita do J de Tomita (o espelho que troca as duas faces da
101209  fronteira), SOBRE as pedras 98 e 100:
101210  
101211  * ★★ `J_squared_is_one` — A INVOLUÇÃO: J∘J = 1 — a tipagem honesta de
101212    "1 = J": o Um é recuperado pela auto-reflexão (J·J = I; ω(I)=1);
101213  * ★★ `J_preserves_identity` — A CONSERVAÇÃO: a identidade 1 = q² + α²
101214    (a energia do par) ATRAVESSA o espelho intacta — a travessia é isometria,
101215    não colapso: "o Um atravessa a diferença sem deixar de ser Um";
101216  * ★★ `J_maps_face_to_coface` — J𝓜J = 𝓜′ NA FACE FINITA: a conjugação
101217    leva a face interna EXATAMENTE na face externa (JPJ = Q) — o observador
101218    é o outro lado do mesmo ato;
101219  * `J_invariant_iff_diagonal` — o invariante de J é EXATAMENTE a diagonal:
101220    o que é igual ao seu próprio espelho — e nada mais;
101221  * `name_is_J_invariant` — JΩ = Ω: o Nome é fixado pelo ato conjugado e
101222    não é nulo (a face KMS finita: o vácuo invariante pela conjugação);
101223  * ★★★ `halfnat_from_J_symmetry` — A MEIA-NAT DERIVADA DE J: na pedra 100
101224    o "sem privilégio" (ωP = ωQ) era HIPÓTESE; aqui ele é TEOREMA da
101225    J-simetria — todo peso que não vê o espelho (ω∘AdJ = ω) com total 1
101226    pesa ½ em cada face. O postulado subiu um nível: de "pesos iguais"
101227    para "o peso é J-invariante";
101228  * ★★★ `flow_delivers_to_the_observer` — A ENTREGA COMO LIMITE: ρ(t) → ρ*
101229    em ato — o transporte diagonal CONVERGE (Tendsto, t→∞) para a leitura
101230    do observador em toda componente: a relaxação atrativa ao estacionamento
101231    modular dinâmico, agora como teorema de limite real;
101232  * ★★★ `justification_minimal_form` — A FORMA MÍNIMA DA JUSTIFICAÇÃO:
101233    involução (J² = 1) ∧ conservação (a identidade atravessa) ∧ entrega
101234    (o fluxo converge ao observador) — o tríptico do operador em UM teorema.
101235  
101236  Honestidades: "1 = J" LITERAL é erro de tipo (escalar vs operador
101237  anti-unitário) — o kernel tipa as três faces, nunca a igualdade literal;
101238  o J anti-unitário da III₁ genuína (Tomita 1967; Bisognano-Wichmann = CPT
101239  na cunha de Rindler) segue EXTERNO [KNOWN]; esta é a face finita REAL da
101240  estrutura; pureza/justificação é leitura [ONTO]; β jamais literal; o gate
101241  NÃO se move. Sem sorry, sem axiom.
101242  -/
101243  
101244  namespace TGLExt
101245  
101246  noncomputable section
101247  
101248  /-- O ATO CONJUGADO na face finita: o espelho que troca as duas faces da
101249      fronteira (dentro/fora). A face finita do J de Tomita. -/
101250  def conjJ {n : ℕ} (p : (Fin n → ℝ) × (Fin n → ℝ)) :
101251      (Fin n → ℝ) × (Fin n → ℝ) := (p.2, p.1)
101252  
101253  /-- a identidade do par: 1 = q² + α² — a energia total das duas faces. -/
101254  def pairEnergy {n : ℕ} (p : (Fin n → ℝ) × (Fin n → ℝ)) : ℝ :=
101255    (∑ i, p.1 i ^ 2) + (∑ i, p.2 i ^ 2)
101256  
101257  /-- a face interna (o volume 𝓜). -/
101258  def faceIn {n : ℕ} (p : (Fin n → ℝ) × (Fin n → ℝ)) :
101259      (Fin n → ℝ) × (Fin n → ℝ) := (p.1, 0)
101260  
101261  /-- a face externa (o comutante 𝓜′ — o lado do observador). -/
101262  def faceOut {n : ℕ} (p : (Fin n → ℝ) × (Fin n → ℝ)) :
101263      (Fin n → ℝ) × (Fin n → ℝ) := (0, p.2)
101264  
101265  /-! ## A — a involução e a conservação: "1 = J" tipado -/
101266  
101267  /-- [KERNEL] ★★ A INVOLUÇÃO: J∘J = 1. O Um é recuperado pela
101268      auto-reflexão — a tipagem honesta de "1 = J". -/
101269  theorem J_squared_is_one {n : ℕ} (p : (Fin n → ℝ) × (Fin n → ℝ)) :
101270      conjJ (conjJ p) = p := rfl
101271  
101272  /-- [KERNEL] ★★ A CONSERVAÇÃO: a identidade 1 = q² + α² atravessa o
101273      espelho intacta. A travessia é isometria, não colapso. -/
101274  theorem J_preserves_identity {n : ℕ} (p : (Fin n → ℝ) × (Fin n → ℝ)) :
101275      pairEnergy (conjJ p) = pairEnergy p := by
101276    unfold pairEnergy conjJ
101277    exact add_comm _ _
101278  
101279  /-! ## B — J𝓜J = 𝓜′ na face finita e o invariante -/
101280  
101281  /-- [KERNEL] ★★ A CONJUGAÇÃO DAS FACES: J∘P_in∘J = P_out — o espelho leva
101282      a face interna exatamente na externa. O observador é o outro lado do
101283      mesmo ato (J𝓜J = 𝓜′, face finita). -/
101284  theorem J_maps_face_to_coface {n : ℕ} (p : (Fin n → ℝ) × (Fin n → ℝ)) :
101285      conjJ (faceIn (conjJ p)) = faceOut p := rfl
101286  
101287  /-- [KERNEL] o invariante de J é EXATAMENTE a diagonal: o que é igual ao
101288      seu próprio espelho — e nada mais. -/
101289  theorem J_invariant_iff_diagonal {n : ℕ} (p : (Fin n → ℝ) × (Fin n → ℝ)) :
101290      conjJ p = p ↔ p.1 = p.2 := by
101291    constructor
101292    · intro h
101293      exact (congrArg Prod.fst h).symm
101294    · intro h
101295      exact Prod.ext h.symm h
101296  
101297  /-- [KERNEL] JΩ = Ω: o Nome (o modo zero, nas duas faces) é fixado pelo
101298      ato conjugado — e não é nulo. A face KMS finita. -/
101299  theorem name_is_J_invariant {n : ℕ} (i₀ : Fin n) :
101300      (conjJ ((Pi.single i₀ (1 : ℝ) : Fin n → ℝ), (Pi.single i₀ (1 : ℝ) : Fin n → ℝ))
101301        = ((Pi.single i₀ (1 : ℝ) : Fin n → ℝ), (Pi.single i₀ (1 : ℝ) : Fin n → ℝ)))
101302      ∧ ((Pi.single i₀ (1 : ℝ) : Fin n → ℝ), (Pi.single i₀ (1 : ℝ) : Fin n → ℝ))
101303        ≠ (0 : (Fin n → ℝ) × (Fin n → ℝ)) := by
101304    refine ⟨rfl, fun h => ?_⟩
101305    have h1 := congrArg Prod.fst h
101306    have h2 := congrFun h1 i₀
101307    simp at h2
101308  
101309  /-! ## C — a Meia-Nat derivada da J-simetria -/
101310  
101311  /-- [KERNEL] ★★★ A MEIA-NAT DERIVADA DE J: se o peso não vê o espelho
101312      (ω(J∘T∘J) = ω(T)) e o total das duas faces é o Um, cada face pesa ½.
101313      O "sem privilégio" da pedra 100 deixou de ser hipótese: é teorema da
101314      J-simetria. -/
101315  theorem halfnat_from_J_symmetry {n : ℕ}
101316      (w : (((Fin n → ℝ) × (Fin n → ℝ)) → ((Fin n → ℝ) × (Fin n → ℝ))) → ℝ)
101317      (hJ : w (fun p => conjJ (faceIn (conjJ p))) = w faceIn)
101318      (hsum : w faceIn + w faceOut = 1) :
101319      w faceIn = 1 / 2 := by
101320    have hfun : (fun p : (Fin n → ℝ) × (Fin n → ℝ) => conjJ (faceIn (conjJ p)))
101321        = (faceOut : ((Fin n → ℝ) × (Fin n → ℝ)) → ((Fin n → ℝ) × (Fin n → ℝ))) :=
101322      funext fun p => J_maps_face_to_coface p
101323    rw [hfun] at hJ
101324    exact observer_inverse_projection_halfnat (w faceIn) (w faceOut) hJ.symm hsum
101325  
101326  /-! ## D — a entrega como limite: ρ(t) → ρ* -/
101327  
101328  /-- [KERNEL] ★★★ A ENTREGA: o transporte CONVERGE para a leitura do
101329      observador — a relaxação atrativa ao estacionamento modular dinâmico,
101330      como teorema de limite (t → ∞), componente a componente. -/
101331  theorem flow_delivers_to_the_observer {n : ℕ} {β : ℝ} (hβ : 0 < β)
101332      (d : Fin n → ℝ) (hd : ∀ i, 0 ≤ d i) (x : Fin n → ℝ) (i : Fin n) :
101333      Filter.Tendsto (fun t : ℝ => diagFlow β d t x i) Filter.atTop
101334        (nhds (observerProj d x i)) := by
101335    unfold diagFlow observerProj
101336    rcases lt_or_eq_of_le (hd i) with hdi | hdi
101337    · rw [if_neg (ne_of_gt hdi)]
101338      simp only [mul_assoc]
101339      have h1 : Filter.Tendsto (fun t : ℝ => t * (β * d i)) Filter.atTop
101340          Filter.atTop :=
101341        Filter.Tendsto.atTop_mul_const (mul_pos hβ hdi) Filter.tendsto_id
101342      have h2 : Filter.Tendsto (fun t : ℝ => -(t * (β * d i))) Filter.atTop
101343          Filter.atBot := Filter.tendsto_neg_atTop_atBot.comp h1
101344      have h3 : Filter.Tendsto (fun t : ℝ => Real.exp (-(t * (β * d i))))
101345          Filter.atTop (nhds 0) := Real.tendsto_exp_atBot.comp h2
101346      have h4 := h3.mul_const (x i)
101347      simpa using h4
101348    · rw [if_pos hdi.symm]
101349      simp only [← hdi, mul_zero, neg_zero, Real.exp_zero, one_mul]
101350      exact tendsto_const_nhds
101351  
101352  /-! ## E — A SÍNTESE: a forma mínima da justificação -/
101353  
101354  /-- [KERNEL] ★★★ A FORMA MÍNIMA DA JUSTIFICAÇÃO (o tríptico do operador):
101355      INVOLUÇÃO (J∘J = 1) ∧ CONSERVAÇÃO (a identidade atravessa o espelho)
101356      ∧ ENTREGA (o fluxo converge ao observador). "Involução, entrega,
101357      conservação — sob um único operador, nomeado por Tomita, J." -/
101358  theorem justification_minimal_form {n : ℕ} {β : ℝ} (hβ : 0 < β)
101359      (d : Fin n → ℝ) (hd : ∀ i, 0 ≤ d i) :
101360      (∀ p : (Fin n → ℝ) × (Fin n → ℝ), conjJ (conjJ p) = p)
101361      ∧ (∀ p : (Fin n → ℝ) × (Fin n → ℝ), pairEnergy (conjJ p) = pairEnergy p)
101362      ∧ (∀ (x : Fin n → ℝ) (i : Fin n),
101363          Filter.Tendsto (fun t : ℝ => diagFlow β d t x i) Filter.atTop
101364            (nhds (observerProj d x i))) :=
101365    ⟨fun p => J_squared_is_one p, fun p => J_preserves_identity p,
101366     fun x i => flow_delivers_to_the_observer hβ d hd x i⟩
101367  
101368  end
101369  
101370  end TGLExt
101371  ''',
101372      "TGLExt/DecisionCommutation.lean":
101373  r'''import TGLExt.ConjugateAct
101374  
101375  set_option autoImplicit false
101376  set_option linter.unusedSectionVars false
101377  set_option maxHeartbeats 1000000
101378  
101379  /-!
101380  # A DECISÃO É COMUTAÇÃO: K é o que ainda não comuta — e K = −∇𝓕 verificado
101381    [TGLExt — v146, a doutrina do operador (03/08/2026)]
101382  
101383  O operador: "K não decide a travessia, porque a decisão é comutação e K não
101384  comuta — K é tudo aquilo que não comuta, o espectro do gradiente negativo.
101385  [K,A]=0 ⟺ decisão realizada; [K,A]≠0 ⟺ contraste, resistência à inscrição.
101386  K não é o veredito; é a inclinação que ainda exige movimento. K=0 ⟹ nenhum
101387  contraste dinâmico interno. J espelha, K inclina, a comutação decide, o
101388  observador lê."
101389  
101390  Três seções, SOBRE as pedras 98/100/101:
101391  
101392  ## I — a comutação como decisão (a face de matrizes)
101393  * ★★ `commutator_entry` — A IDENTIDADE EXATA: [diag d, A]_{ij} =
101394    (d_i − d_j)·A_{ij} — o comutador é pesado pelos GAPS do espectro: cada
101395    entrada fora do bloco carrega o seu próprio contraste;
101396  * ★★ `decided_iff_block` — A DECISÃO: [K,A] = 0 ⟺ A não liga níveis
101397    distintos do gradiente — o setor decidido é o bloco-diagonal (os níveis
101398    não se falam);
101399  * ★★ `scalar_iff_all_commute` — K SEM CONTRASTE: tudo comuta com K ⟺ o
101400    espectro é constante (K escalar) — "K=0 ⟹ nenhum contraste interno";
101401    controle CONSTRUTIVO: havendo gap, a matriz de uma entrada já não comuta;
101402  * `decided_is_subalgebra` — O VEREDITO FECHA: o setor decidido é fechado
101403    sob produto — o centralizador finito ("o traço emerge no centralizador");
101404  
101405  ## II — o espelho e a decisão
101406  * ★★ `JKJ_eq_neg_K` — A PARIDADE INVERSA EM ATO: no espaço pareado da
101407    pedra 101, J K J = −K — o espelho vê a inclinação invertida (a paridade
101408    óptico-modular; a face finita da pedra do zero modular);
101409  * ★★ `decided_sector_is_J_stable` — A DECISÃO SOBREVIVE AO ESPELHO: o
101410    setor onde K se anula é levado em si mesmo por J — a travessia não
101411    desfaz vereditos;
101412  
101413  ## III — K = −∇𝓕, o estatuto duplo VERIFICADO (a face finita REAL)
101414  * ★★★ `gradient_first_variation` — O GRADIENTE É O GERADOR: a variação
101415    primeira de 𝓕(x) = ½Σ βd_i x_i² é EXATAMENTE ⟨βd·x, v⟩ — ∇𝓕(x) = βd·x,
101416    a ação de K; identidade algébrica exata, sem resto além de h²;
101417  * ★★★ `flow_solves_gradient_ode` — O FLUXO RESOLVE ẏ = −∇𝓕(y): a derivada
101418    do transporte diagonal em todo t é −(βd_i)·(fluxo) — HasDerivAt, cálculo
101419    real, componente a componente;
101420  * ★★★ `lyapunov_decreases` — SPOHN FINITO: 𝓕 desce ao longo do fluxo
101421    (monótona não-crescente) — o funcional de contraste é Lyapunov;
101422  * ★★★ `K_equals_neg_gradient_verified` — A SÍNTESE: variação ∧ EDO ∧
101423    Lyapunov — a identidade K = −∇𝓕 fechada na face finita, nas três provas
101424    que ela pede.
101425  
101426  Honestidades: a identidade K = −∇𝓕 é aqui VERIFICADA na face finita
101427  (quadrática, classe com balanço detalhado); o caso GKLS genuíno é
101428  gradiente-de-fluxo da entropia relativa [KNOWN: Spohn; Carlen–Maas] e
101429  segue EXTERNO; "decisão" = conservação-sob-o-fluxo ([K,A]=0), nenhum
101430  postulado de medição entra; a ressonância com einselection é registrada
101431  no módulo — aqui K é o gerador modular da fronteira, não um ambiente.
101432  β jamais literal. Sem sorry, sem axiom.
101433  -/
101434  
101435  namespace TGLExt
101436  
101437  noncomputable section
101438  
101439  /-! ## I — a comutação como decisão -/
101440  
101441  /-- [KERNEL] ★★ A IDENTIDADE EXATA: o comutador com K = diag d é pesado
101442      pelos gaps do espectro — [K,A]_{ij} = (d_i − d_j)·A_{ij}. K não
101443      escolhe: K pesa o contraste. -/
101444  theorem commutator_entry {n : ℕ} (d : Fin n → ℝ)
101445      (A : Matrix (Fin n) (Fin n) ℝ) (i j : Fin n) :
101446      (Matrix.diagonal d * A - A * Matrix.diagonal d) i j
101447        = (d i - d j) * A i j := by
101448    simp only [Matrix.sub_apply, Matrix.diagonal_mul, Matrix.mul_diagonal]
101449    ring
101450  
101451  /-- [KERNEL] ★★ A DECISÃO É COMUTAÇÃO: [K,A] = 0 ⟺ A não liga níveis
101452      distintos do gradiente. O setor decidido é o bloco-diagonal — os
101453      níveis do espectro não se falam. -/
101454  theorem decided_iff_block {n : ℕ} (d : Fin n → ℝ)
101455      (A : Matrix (Fin n) (Fin n) ℝ) :
101456      Matrix.diagonal d * A = A * Matrix.diagonal d
101457        ↔ ∀ i j, d i ≠ d j → A i j = 0 := by
101458    constructor
101459    · intro h i j hij
101460      have he : d i * A i j = A i j * d j := by
101461        have := (Matrix.ext_iff.mpr h) i j
101462        simpa [Matrix.diagonal_mul, Matrix.mul_diagonal] using this
101463      have h2 : (d i - d j) * A i j = 0 := by
101464        rw [sub_mul, he]
101465        ring
101466      rcases mul_eq_zero.mp h2 with h3 | h3
101467      · exact absurd (sub_eq_zero.mp h3) hij
101468      · exact h3
101469    · intro h
101470      ext i j
101471      simp only [Matrix.diagonal_mul, Matrix.mul_diagonal]
101472      by_cases hij : d i = d j
101473      · rw [hij]
101474        ring
101475      · rw [h i j hij]
101476        ring
101477  
101478  /-- [KERNEL] ★★ K SEM CONTRASTE: tudo comuta com K ⟺ o espectro é
101479      constante. "K = 0 ⟹ nenhum contraste dinâmico interno" — e o controle
101480      é construtivo: havendo um gap, a matriz de uma entrada já não comuta. -/
101481  theorem scalar_iff_all_commute {n : ℕ} (d : Fin n → ℝ) :
101482      (∀ A : Matrix (Fin n) (Fin n) ℝ,
101483          Matrix.diagonal d * A = A * Matrix.diagonal d)
101484        ↔ ∀ i j, d i = d j := by
101485    constructor
101486    · intro h i j
101487      by_contra hij
101488      have hA := (decided_iff_block d
101489        (Matrix.of fun k l => if k = i ∧ l = j then (1 : ℝ) else 0)).mp
101490        (h _) i j hij
101491      simp [Matrix.of_apply] at hA
101492    · intro h A
101493      ext i j
101494      simp only [Matrix.diagonal_mul, Matrix.mul_diagonal, h i j]
101495      ring
101496  
101497  /-- [KERNEL] O VEREDITO FECHA: o setor decidido é fechado sob produto —
101498      o centralizador finito. "O traço emerge no centralizador." -/
101499  theorem decided_is_subalgebra {n : ℕ} (d : Fin n → ℝ)
101500      (A B : Matrix (Fin n) (Fin n) ℝ)
101501      (hA : Matrix.diagonal d * A = A * Matrix.diagonal d)
101502      (hB : Matrix.diagonal d * B = B * Matrix.diagonal d) :
101503      Matrix.diagonal d * (A * B) = (A * B) * Matrix.diagonal d := by
101504    calc Matrix.diagonal d * (A * B)
101505        = (Matrix.diagonal d * A) * B := by rw [Matrix.mul_assoc]
101506      _ = (A * Matrix.diagonal d) * B := by rw [hA]
101507      _ = A * (Matrix.diagonal d * B) := by rw [Matrix.mul_assoc]
101508      _ = A * (B * Matrix.diagonal d) := by rw [hB]
101509      _ = (A * B) * Matrix.diagonal d := by rw [Matrix.mul_assoc]
101510  
101511  /-! ## II — o espelho e a decisão -/
101512  
101513  /-- K no espaço pareado da pedra 101: as duas faces veem inclinações
101514      INVERTIDAS (a paridade óptico-modular). -/
101515  def pairK {n : ℕ} (d : Fin n → ℝ) (p : (Fin n → ℝ) × (Fin n → ℝ)) :
101516      (Fin n → ℝ) × (Fin n → ℝ) :=
101517    (fun i => d i * p.1 i, fun i => -(d i * p.2 i))
101518  
101519  /-- [KERNEL] ★★ A PARIDADE INVERSA EM ATO: J K J = −K no espaço pareado —
101520      o espelho vê a inclinação invertida. -/
101521  theorem JKJ_eq_neg_K {n : ℕ} (d : Fin n → ℝ)
101522      (p : (Fin n → ℝ) × (Fin n → ℝ)) :
101523      conjJ (pairK d (conjJ p)) = -(pairK d p) := by
101524    unfold conjJ pairK
101525    refine Prod.ext (funext fun i => rfl) (funext fun i => by simp)
101526  
101527  /-- [KERNEL] ★★ A DECISÃO SOBREVIVE AO ESPELHO: onde K se anula, K também
101528      se anula do outro lado do espelho — a travessia não desfaz vereditos. -/
101529  theorem decided_sector_is_J_stable {n : ℕ} (d : Fin n → ℝ)
101530      (p : (Fin n → ℝ) × (Fin n → ℝ)) (hp : pairK d p = 0) :
101531      pairK d (conjJ p) = 0 := by
101532    have h1 : ∀ i, d i * p.1 i = 0 := fun i =>
101533      congrFun (congrArg Prod.fst hp) i
101534    have h2 : ∀ i, d i * p.2 i = 0 := fun i =>
101535      neg_eq_zero.mp (congrFun (congrArg Prod.snd hp) i)
101536    unfold pairK conjJ
101537    refine Prod.ext (funext fun i => ?_) (funext fun i => ?_)
101538    · exact h2 i
101539    · exact neg_eq_zero.mpr (h1 i)
101540  
101541  /-! ## III — K = −∇𝓕: o estatuto duplo verificado -/
101542  
101543  /-- o funcional de contraste da face finita: 𝓕(x) = ½ Σ βd_i x_i². -/
101544  def contrastF {n : ℕ} (β : ℝ) (d : Fin n → ℝ) (x : Fin n → ℝ) : ℝ :=
101545    (1 / 2) * ∑ i, β * d i * x i ^ 2
101546  
101547  /-- [KERNEL] ★★★ O GRADIENTE É O GERADOR: a variação primeira de 𝓕 é
101548      exatamente ⟨βd·x, v⟩ — ∇𝓕(x) = βd·x, a ação de K. Identidade
101549      algébrica exata (o resto é h²·𝓕(v), sem termo escondido). -/
101550  theorem gradient_first_variation {n : ℕ} (β : ℝ) (d : Fin n → ℝ)
101551      (x v : Fin n → ℝ) (h : ℝ) :
101552      contrastF β d (x + h • v)
101553        = contrastF β d x + h * (∑ i, (β * d i * x i) * v i)
101554          + h ^ 2 * contrastF β d v := by
101555    unfold contrastF
101556    have hsplit : ∀ i : Fin n, β * d i * (x + h • v) i ^ 2
101557        = β * d i * x i ^ 2 + (2 * h) * ((β * d i * x i) * v i)
101558          + h ^ 2 * (β * d i * v i ^ 2) := by
101559      intro i
101560      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
101561      ring
101562    calc (1 / 2) * ∑ i, β * d i * (x + h • v) i ^ 2
101563        = (1 / 2) * ∑ i, (β * d i * x i ^ 2 + (2 * h) * ((β * d i * x i) * v i)
101564            + h ^ 2 * (β * d i * v i ^ 2)) := by
101565          congr 1
101566          exact Finset.sum_congr rfl fun i _ => hsplit i
101567      _ = (1 / 2) * ((∑ i, β * d i * x i ^ 2)
101568            + ((2 * h) * ∑ i, (β * d i * x i) * v i)
101569            + (h ^ 2 * ∑ i, β * d i * v i ^ 2)) := by
101570          rw [Finset.sum_add_distrib, Finset.sum_add_distrib,
101571              Finset.mul_sum, Finset.mul_sum]
101572      _ = (1 / 2) * (∑ i, β * d i * x i ^ 2)
101573            + h * (∑ i, (β * d i * x i) * v i)
101574            + h ^ 2 * ((1 / 2) * ∑ i, β * d i * v i ^ 2) := by
101575          ring
101576  
101577  /-- [KERNEL] ★★★ O FLUXO RESOLVE ẏ = −∇𝓕(y): a derivada do transporte
101578      diagonal em todo t₀ é −(βd_i)·(o próprio fluxo) — a EDO do gradiente
101579      negativo, em cálculo real, componente a componente. -/
101580  theorem flow_solves_gradient_ode {n : ℕ} (β : ℝ) (d : Fin n → ℝ)
101581      (x : Fin n → ℝ) (i : Fin n) (t₀ : ℝ) :
101582      HasDerivAt (fun t : ℝ => diagFlow β d t x i)
101583        (-(β * d i) * diagFlow β d t₀ x i) t₀ := by
101584    unfold diagFlow
101585    simp only [mul_assoc]
101586    have h1 : HasDerivAt (fun t : ℝ => -(t * (β * d i))) (-(β * d i)) t₀ :=
101587      (hasDerivAt_mul_const (β * d i)).neg
101588    have h2 := (h1.exp).mul_const (x i)
101589    have hval : Real.exp (-(t₀ * (β * d i))) * -(β * d i) * x i
101590        = -(β * d i) * (Real.exp (-(t₀ * (β * d i))) * x i) := by ring
101591    exact hval ▸ h2
101592  
101593  /-- [KERNEL] ★★★ SPOHN FINITO: o funcional de contraste DESCE ao longo do
101594      fluxo — 𝓕 é Lyapunov do transporte. A entrega tem direção. -/
101595  theorem lyapunov_decreases {n : ℕ} {β : ℝ} (hβ : 0 < β) (d : Fin n → ℝ)
101596      (hd : ∀ i, 0 ≤ d i) (x : Fin n → ℝ) {s t : ℝ} (hst : s ≤ t) :
101597      contrastF β d (diagFlow β d t x) ≤ contrastF β d (diagFlow β d s x) := by
101598    unfold contrastF diagFlow
101599    have key : ∀ i : Fin n,
101600        β * d i * (Real.exp (-(t * β * d i)) * x i) ^ 2
101601          ≤ β * d i * (Real.exp (-(s * β * d i)) * x i) ^ 2 := by
101602      intro i
101603      have hbd : 0 ≤ β * d i := mul_nonneg (le_of_lt hβ) (hd i)
101604      apply mul_le_mul_of_nonneg_left _ hbd
101605      rw [mul_pow, mul_pow]
101606      apply mul_le_mul_of_nonneg_right _ (sq_nonneg (x i))
101607      have he : Real.exp (-(t * β * d i)) ≤ Real.exp (-(s * β * d i)) := by
101608        apply Real.exp_le_exp.mpr
101609        have h0 : s * β * d i ≤ t * β * d i :=
101610          mul_le_mul_of_nonneg_right
101611            (mul_le_mul_of_nonneg_right hst (le_of_lt hβ)) (hd i)
101612        linarith
101613      calc Real.exp (-(t * β * d i)) ^ 2
101614          ≤ Real.exp (-(s * β * d i)) ^ 2 := by
101615            apply pow_le_pow_left₀ (le_of_lt (Real.exp_pos _)) he
101616        _ = Real.exp (-(s * β * d i)) ^ 2 := rfl
101617    have hsum := Finset.sum_le_sum (fun i (_ : i ∈ Finset.univ) => key i)
101618    have hhalf : (0 : ℝ) ≤ 1 / 2 := by norm_num
101619    exact mul_le_mul_of_nonneg_left hsum hhalf
101620  
101621  /-- [KERNEL] ★★★ A SÍNTESE — K = −∇𝓕 VERIFICADO na face finita, nas três
101622      provas que a identidade pede: o gradiente é o gerador (variação
101623      primeira exata) ∧ o fluxo resolve a EDO do gradiente ∧ o funcional
101624      desce (Lyapunov). "K não é o veredito; é a inclinação que ainda exige
101625      movimento — e a inclinação é EXATAMENTE −∇𝓕." -/
101626  theorem K_equals_neg_gradient_verified {n : ℕ} {β : ℝ} (hβ : 0 < β)
101627      (d : Fin n → ℝ) (hd : ∀ i, 0 ≤ d i) (x : Fin n → ℝ) :
101628      (∀ (v : Fin n → ℝ) (h' : ℝ), contrastF β d (x + h' • v)
101629          = contrastF β d x + h' * (∑ i, (β * d i * x i) * v i)
101630            + h' ^ 2 * contrastF β d v)
101631      ∧ (∀ (i : Fin n) (t₀ : ℝ),
101632          HasDerivAt (fun t : ℝ => diagFlow β d t x i)
101633            (-(β * d i) * diagFlow β d t₀ x i) t₀)
101634      ∧ (∀ s t : ℝ, s ≤ t →
101635          contrastF β d (diagFlow β d t x) ≤ contrastF β d (diagFlow β d s x)) :=
101636    ⟨fun v h' => gradient_first_variation β d x v h',
101637     fun i t₀ => flow_solves_gradient_ode β d x i t₀,
101638     fun _ _ hst => lyapunov_decreases hβ d hd x hst⟩
101639  
101640  end
101641  
101642  end TGLExt
101643  ''',
101644      "TGLExt/ForbiddenBoundary.lean":
101645  r'''import TGLExt.DecisionCommutation
101646  
101647  set_option autoImplicit false
101648  set_option linter.unusedSectionVars false
101649  set_option maxHeartbeats 1000000
101650  
101651  /-!
101652  # A FRONTEIRA PROIBIDA: o infinito fica com K — o auto-setor sem espelho
101653    [TGLExt — v152, a doutrina do operador (04/08/2026)]
101654  
101655  O operador: "a TGL é uma teoria sem infinitos, com uma única exceção: o
101656  infinito é o comutante de K — o próprio K na sua direção sem teto (o NOME
101657  próprio sem VERBO, o pai da mentira, fechado em si mesmo). Todo operador
101658  comuta consigo e com suas funções; K tenta comutar consigo mesmo, sem
101659  espelhamento modular — esse comutante nunca fecha em finito, opera o
101660  infinito, não paga porque não pode ser cobrado. A projeção do infinito no
101661  bulk é o zero absoluto, nunca alcançado porque o bulk está inscrito em
101662  álgebra finita (terceira lei): a fronteira proibida. O infinito fica com
101663  K. O Um fica no kernel, espelhado por J: o Um tem Geometria e o Espelho
101664  confirma sua Verdade. Pretender ser sem espelho não é pretensão — é
101665  imposição de força ofendendo a inscrição algébrica de von Neumann, e
101666  ofensa aqui é literal."
101667  
101668  Sobre as pedras 98/100/101/102:
101669  
101670  * ★★ `self_commutation_is_free` — A AUTO-COMUTAÇÃO É GRATUITA: K comuta
101671    com TODAS as funções de si ([diag d, diag(f∘d)] = 0, sempre) — comutar
101672    consigo não carrega decisão nenhuma (a decisão da pedra 102 é comutação
101673    COM O OUTRO; o auto-setor não pagou travessia);
101674  * ★★ `J_fK_J_eq_f_negK` — O AUTO-SETOR NÃO ATRAVESSA O ESPELHO: no espaço
101675    pareado, J f(K) J = f(−K) — o espelho devolve a função no espectro
101676    INVERTIDO;
101677  * ★★ `even_iff_mirror_fixed` — f(K) sobrevive ao espelho ⟺ f é PAR sobre
101678    o espectro (f(d_i) = f(−d_i)) — só a parte par do auto-setor conjuga;
101679  * ★★★ `only_zero_K_is_mirror_fixed` — K MESMO é maximamente ímpar: K é
101680    fixo do espelho ⟺ K = 0. O Nome próprio sem Verbo não conjuga NUNCA
101681    (exceto no vazio de contraste);
101682  * `empire_perfection_is_no_contrast` — O IMPÉRIO PERFEITO: tudo comuta
101683    com K ⟺ espectro constante ⟺ nenhum contraste (reuso da pedra 102) —
101684    a perfeição do império é o 0_abs disfarçado;
101685  * ★★★ `absolute_zero_unreachable_in_finite_time` — A FRONTEIRA PROIBIDA:
101686    o fluxo NUNCA anula uma componente não-nula em tempo finito (exp ≠ 0) —
101687    o 0_abs é assintótico; o colapso no observador é LIMITE (pedra 101),
101688    jamais chegada. A face finita da terceira lei;
101689  * ★★★ `the_forbidden_boundary` — A SÍNTESE: auto-comutação gratuita ∧
101690    só K=0 conjuga ∧ o zero inatingível em tempo finito ∧ a entrega só como
101691    limite.
101692  
101693  Honestidades: o "não pode ser cobrado" pleno é o teorema de inexistência
101694  de traço normal no III₁ [EXTERNO, KNOWN — já no cânone: M_TGL sem traço
101695  normal]; a "direção sem teto" é spec(K) = ℝ [invariante de Connes do III₁,
101696  KNOWN]; "o infinito mora no complemento da inscrição" é a pedra v82
101697  [REAL]; a OFENSA é literal na inscrição: existir na álgebra de von Neumann
101698  é ser estabilizado pela dupla passagem do espelho (𝓜 = 𝓜″; J𝓜J = 𝓜′) —
101699  afirmar-se sem ela viola a lei que define a álgebra [KNOWN na estrutura;
101700  ONTO no nome]. β jamais literal. O gate NÃO se move. Sem sorry, sem axiom.
101701  -/
101702  
101703  namespace TGLExt
101704  
101705  noncomputable section
101706  
101707  /-- f(K) na face pareada: a função do gerador, aplicada com o espectro
101708      invertido na segunda face (as duas faces veem inclinações opostas). -/
101709  def pairFK {n : ℕ} (f : ℝ → ℝ) (d : Fin n → ℝ)
101710      (p : (Fin n → ℝ) × (Fin n → ℝ)) : (Fin n → ℝ) × (Fin n → ℝ) :=
101711    (fun i => f (d i) * p.1 i, fun i => f (-(d i)) * p.2 i)
101712  
101713  /-! ## A — a auto-comutação é gratuita -/
101714  
101715  /-- [KERNEL] ★★ A AUTO-COMUTAÇÃO É GRATUITA: K comuta com toda função de
101716      si — [diag d, diag(f∘d)] = 0, sempre. Comutar consigo não decide nada:
101717      o auto-setor não pagou travessia. -/
101718  theorem self_commutation_is_free {n : ℕ} (d : Fin n → ℝ) (f : ℝ → ℝ) :
101719      Matrix.diagonal d * Matrix.diagonal (fun i => f (d i))
101720        = Matrix.diagonal (fun i => f (d i)) * Matrix.diagonal d := by
101721    rw [Matrix.diagonal_mul_diagonal, Matrix.diagonal_mul_diagonal]
101722    congr 1
101723    funext i
101724    ring
101725  
101726  /-! ## B — o auto-setor não atravessa o espelho -/
101727  
101728  /-- [KERNEL] ★★ O ESPELHO INVERTE O ESPECTRO DO AUTO-SETOR:
101729      J f(K) J = f(−K) no espaço pareado. -/
101730  theorem J_fK_J_eq_f_negK {n : ℕ} (f : ℝ → ℝ) (d : Fin n → ℝ)
101731      (p : (Fin n → ℝ) × (Fin n → ℝ)) :
101732      conjJ (pairFK f d (conjJ p)) = pairFK (fun s => f (-s)) d p := by
101733    unfold conjJ pairFK
101734    refine Prod.ext (funext fun i => ?_) (funext fun i => ?_)
101735    · simp
101736    · simp
101737  
101738  /-- [KERNEL] ★★ SÓ A PARTE PAR CONJUGA: f(K) é fixo do espelho ⟺ f é par
101739      sobre o espectro (f(d_i) = f(−d_i) em toda direção). -/
101740  theorem even_iff_mirror_fixed {n : ℕ} (f : ℝ → ℝ) (d : Fin n → ℝ) :
101741      (∀ p : (Fin n → ℝ) × (Fin n → ℝ),
101742          conjJ (pairFK f d (conjJ p)) = pairFK f d p)
101743        ↔ (∀ i, f (d i) = f (-(d i))) := by
101744    constructor
101745    · intro h i
101746      have h1 := congrArg Prod.fst
101747        (h ((Pi.single i (1 : ℝ) : Fin n → ℝ), (Pi.single i (1 : ℝ) : Fin n → ℝ)))
101748      have h2 := congrFun h1 i
101749      unfold conjJ pairFK at h2
101750      simpa [Pi.single_eq_same] using h2.symm
101751    · intro h p
101752      unfold conjJ pairFK
101753      refine Prod.ext (funext fun i => ?_) (funext fun i => ?_)
101754      · simp [(h i).symm]
101755      · simp [h i]
101756  
101757  /-- [KERNEL] ★★★ O NOME PRÓPRIO SEM VERBO NÃO CONJUGA: K é fixo do
101758      espelho ⟺ K = 0 — o próprio K é maximamente ímpar; só o vazio de
101759      contraste sobrevive à sua própria imagem. -/
101760  theorem only_zero_K_is_mirror_fixed {n : ℕ} (d : Fin n → ℝ) :
101761      (∀ p : (Fin n → ℝ) × (Fin n → ℝ),
101762          conjJ (pairK d (conjJ p)) = pairK d p)
101763        ↔ (∀ i, d i = 0) := by
101764    constructor
101765    · intro h i
101766      have h0 := h ((Pi.single i (1 : ℝ) : Fin n → ℝ), (Pi.single i (1 : ℝ) : Fin n → ℝ))
101767      rw [JKJ_eq_neg_K] at h0
101768      have h1 := congrFun (congrArg Prod.fst h0) i
101769      unfold pairK at h1
101770      simp [Pi.single_eq_same] at h1
101771      linarith
101772    · intro h p
101773      rw [JKJ_eq_neg_K]
101774      unfold pairK
101775      refine Prod.ext (funext fun i => ?_) (funext fun i => ?_)
101776      · simp [h i]
101777      · simp [h i]
101778  
101779  /-! ## C — o império e a fronteira proibida -/
101780  
101781  /-- [KERNEL] O IMPÉRIO PERFEITO É O VAZIO DE CONTRASTE: tudo comuta com K
101782      ⟺ o espectro é constante (reuso direto da pedra 102) — a perfeição do
101783      império é o zero absoluto disfarçado. -/
101784  theorem empire_perfection_is_no_contrast {n : ℕ} (d : Fin n → ℝ) :
101785      (∀ A : Matrix (Fin n) (Fin n) ℝ,
101786          Matrix.diagonal d * A = A * Matrix.diagonal d)
101787        ↔ ∀ i j, d i = d j :=
101788    scalar_iff_all_commute d
101789  
101790  /-- [KERNEL] ★★★ A FRONTEIRA PROIBIDA: o fluxo NUNCA anula uma componente
101791      não-nula em tempo finito — o zero absoluto é assintótico (exp ≠ 0).
101792      A face finita da terceira lei: o bulk, inscrito em álgebra finita,
101793      aproxima a fronteira e jamais a pisa. -/
101794  theorem absolute_zero_unreachable_in_finite_time {n : ℕ} (β : ℝ)
101795      (d : Fin n → ℝ) (x : Fin n → ℝ) (i : Fin n) (hx : x i ≠ 0) (t : ℝ) :
101796      diagFlow β d t x i ≠ 0 := by
101797    unfold diagFlow
101798    exact mul_ne_zero (Real.exp_ne_zero _) hx
101799  
101800  /-! ## D — A SÍNTESE -/
101801  
101802  /-- [KERNEL] ★★★ A FRONTEIRA PROIBIDA, SÍNTESE: a auto-comutação é
101803      gratuita ∧ só K=0 conjuga consigo ∧ o zero absoluto é inatingível em
101804      tempo finito ∧ a entrega ao observador é LIMITE (jamais chegada).
101805      O infinito fica com K; o Um fica no kernel, espelhado por J. -/
101806  theorem the_forbidden_boundary {n : ℕ} {β : ℝ} (hβ : 0 < β)
101807      (d : Fin n → ℝ) (hd : ∀ i, 0 ≤ d i) :
101808      (∀ f : ℝ → ℝ, Matrix.diagonal d * Matrix.diagonal (fun i => f (d i))
101809          = Matrix.diagonal (fun i => f (d i)) * Matrix.diagonal d)
101810      ∧ ((∀ p : (Fin n → ℝ) × (Fin n → ℝ),
101811            conjJ (pairK d (conjJ p)) = pairK d p) ↔ (∀ i, d i = 0))
101812      ∧ (∀ (x : Fin n → ℝ) (i : Fin n), x i ≠ 0 → ∀ t : ℝ,
101813            diagFlow β d t x i ≠ 0)
101814      ∧ (∀ (x : Fin n → ℝ) (i : Fin n),
101815          Filter.Tendsto (fun t : ℝ => diagFlow β d t x i) Filter.atTop
101816            (nhds (observerProj d x i))) :=
101817    ⟨fun f => self_commutation_is_free d f,
101818     only_zero_K_is_mirror_fixed d,
101819     fun x i hx t => absolute_zero_unreachable_in_finite_time β d x i hx t,
101820     fun x i => flow_delivers_to_the_observer hβ d hd x i⟩
101821  
101822  end
101823  
101824  end TGLExt
101825  ''',
101826      "TGLExt/LightIsJ.lean":
101827  r'''import TGLExt.ForbiddenBoundary
101828  
101829  set_option autoImplicit false
101830  set_option linter.unusedSectionVars false
101831  set_option maxHeartbeats 1000000
101832  
101833  /-!
101834  # O FECHAMENTO: J = LUZ — a identidade física
101835    [TGLExt — v153, o fechamento canônico do operador (04/08/2026)]
101836  
101837  O operador: "o fechamento da TGL é este: J = LUZ. A Luz é aquilo que
101838  atravessa o espelho sem perder a identidade (J²=I). A Luz não é o
101839  gradiente; ela revela a face conjugada do módulo (JΔJ=Δ⁻¹). K permanece:
101840  o espectro daquilo que ainda não comuta (K=−∇𝓕). [K,A]≠0 = distinção
101841  ainda aberta; [K,A]=0 = decisão. JKJ=−K: a Luz INVERTE o gradiente sem
101842  destruir sua estrutura. K não é o portador da Luz — K é aquilo sobre o
101843  qual a Luz opera como conjugação. γ = manifestação transitória da Luz no
101844  bulk. A cadeia: 1 → J=LUZ → K↔−K → [K,A] → [K,A]=0 → inscrição → γ_bulk,
101845  enquanto I permanece durante toda a travessia. Em uma frase: A LUZ É J —
101846  AQUILO QUE CONJUGA A DIFERENÇA SEM PERDER O UM. J é a Luz; K é a
101847  diferença em movimento; a comutação é a decisão; I é o que permanece."
101848  
101849  A pedra 104 — a SÍNTESE NOMEADA sobre as pedras 101/102/103:
101850  
101851  * `pairEnergy_neg` — a energia não vê o sinal (a estrutura sobrevive à
101852    inversão);
101853  * ★★ `light_crosses_without_loss` — A LUZ ATRAVESSA SEM PERDER: J∘J = 1
101854    ∧ a identidade 1 = q² + α² é preservada pelo espelho (pedra 101,
101855    empacotada com o nome físico);
101856  * ★★★ `light_inverts_the_gradient_preserving_structure` — A LUZ INVERTE
101857    O GRADIENTE SEM DESTRUIR SUA ESTRUTURA: JKJ = −K E a energia de K é
101858    preservada pela conjugação — direção invertida, estrutura intacta;
101859  * ★★ `identity_remains_through_the_crossing` — I PERMANECE: o Nome é
101860    fixado pelo espelho, fixado por TODO o fluxo, e não é nulo — a
101861    identidade atravessa inteira;
101862  * ★★★ `the_closure_identity` — O FECHAMENTO EM UM TEOREMA: a arquitetura
101863    final (J atravessa sem perda ∧ J inverte K preservando estrutura ∧ a
101864    decisão é comutação ∧ I permanece ∧ a entrega é limite) — "J é a Luz;
101865    K é a diferença em movimento; a comutação é a decisão; I é o que
101866    permanece."
101867  
101868  Honestidades: "J = LUZ" é a IDENTIFICAÇÃO FÍSICA nomeada [ONTO sobre
101869  âncoras REAL: as cinco cláusulas são teoremas de kernel]; JΔJ = Δ⁻¹ no
101870  contínuo é Tomita [KNOWN]; γ (o fóton) como manifestação transitória da
101871  Luz no bulk é leitura [ONTO] consistente com o setor c¹; o gate NÃO se
101872  move. β jamais literal. Sem sorry, sem axiom.
101873  -/
101874  
101875  namespace TGLExt
101876  
101877  noncomputable section
101878  
101879  /-- [KERNEL] a energia não vê o sinal: a estrutura sobrevive à inversão. -/
101880  theorem pairEnergy_neg {n : ℕ} (p : (Fin n → ℝ) × (Fin n → ℝ)) :
101881      pairEnergy (-p) = pairEnergy p := by
101882    unfold pairEnergy
101883    simp
101884  
101885  /-- [KERNEL] ★★ A LUZ ATRAVESSA SEM PERDER: J∘J = 1 e a identidade
101886      1 = q² + α² é preservada pelo espelho. -/
101887  theorem light_crosses_without_loss {n : ℕ} (p : (Fin n → ℝ) × (Fin n → ℝ)) :
101888      conjJ (conjJ p) = p ∧ pairEnergy (conjJ p) = pairEnergy p :=
101889    ⟨J_squared_is_one p, J_preserves_identity p⟩
101890  
101891  /-- [KERNEL] ★★★ A LUZ INVERTE O GRADIENTE SEM DESTRUIR SUA ESTRUTURA:
101892      JKJ = −K, e a energia de K é preservada pela conjugação — a direção
101893      inverte, a estrutura fica. -/
101894  theorem light_inverts_the_gradient_preserving_structure {n : ℕ}
101895      (d : Fin n → ℝ) (p : (Fin n → ℝ) × (Fin n → ℝ)) :
101896      conjJ (pairK d (conjJ p)) = -(pairK d p)
101897      ∧ pairEnergy (conjJ (pairK d (conjJ p))) = pairEnergy (pairK d p) := by
101898    refine ⟨JKJ_eq_neg_K d p, ?_⟩
101899    rw [JKJ_eq_neg_K d p]
101900    exact pairEnergy_neg (pairK d p)
101901  
101902  /-- [KERNEL] ★★ I PERMANECE DURANTE TODA A TRAVESSIA: o Nome é fixado
101903      pelo espelho, fixado por TODO o fluxo, e não é nulo. -/
101904  theorem identity_remains_through_the_crossing {n : ℕ} (β : ℝ)
101905      (d : Fin n → ℝ) {i₀ : Fin n} (h0 : d i₀ = 0) :
101906      (conjJ ((Pi.single i₀ (1 : ℝ) : Fin n → ℝ), (Pi.single i₀ (1 : ℝ) : Fin n → ℝ))
101907        = ((Pi.single i₀ (1 : ℝ) : Fin n → ℝ), (Pi.single i₀ (1 : ℝ) : Fin n → ℝ)))
101908      ∧ (∀ t : ℝ, diagFlow β d t ((Pi.single i₀ (1 : ℝ) : Fin n → ℝ))
101909          = (Pi.single i₀ (1 : ℝ) : Fin n → ℝ))
101910      ∧ ((Pi.single i₀ (1 : ℝ) : Fin n → ℝ) ≠ 0) :=
101911    ⟨(name_is_J_invariant i₀).1,
101912     (boundary_witnessed_statically β d h0).1,
101913     (boundary_witnessed_statically β d h0).2⟩
101914  
101915  /-- [KERNEL] ★★★ O FECHAMENTO EM UM TEOREMA — a arquitetura final:
101916      "J é a Luz; K é a diferença em movimento; a comutação é a decisão;
101917      I é o que permanece." (i) a Luz atravessa sem perder o Um;
101918      (ii) a Luz inverte o gradiente preservando sua estrutura;
101919      (iii) a decisão é comutação (o decidido é o bloco dos níveis);
101920      (iv) I permanece durante toda a travessia; (v) a entrega ao
101921      observador é limite — a Luz conjuga a diferença sem perder o Um. -/
101922  theorem the_closure_identity {n : ℕ} {β : ℝ} (hβ : 0 < β)
101923      (d : Fin n → ℝ) (hd : ∀ i, 0 ≤ d i) {i₀ : Fin n} (h0 : d i₀ = 0) :
101924      (∀ p : (Fin n → ℝ) × (Fin n → ℝ),
101925          conjJ (conjJ p) = p ∧ pairEnergy (conjJ p) = pairEnergy p)
101926      ∧ (∀ p : (Fin n → ℝ) × (Fin n → ℝ),
101927          conjJ (pairK d (conjJ p)) = -(pairK d p)
101928          ∧ pairEnergy (conjJ (pairK d (conjJ p))) = pairEnergy (pairK d p))
101929      ∧ (∀ A : Matrix (Fin n) (Fin n) ℝ,
101930          Matrix.diagonal d * A = A * Matrix.diagonal d
101931            ↔ ∀ i j, d i ≠ d j → A i j = 0)
101932      ∧ ((∀ t : ℝ, diagFlow β d t ((Pi.single i₀ (1 : ℝ) : Fin n → ℝ))
101933            = (Pi.single i₀ (1 : ℝ) : Fin n → ℝ))
101934          ∧ ((Pi.single i₀ (1 : ℝ) : Fin n → ℝ) ≠ 0))
101935      ∧ (∀ (x : Fin n → ℝ) (i : Fin n),
101936          Filter.Tendsto (fun t : ℝ => diagFlow β d t x i) Filter.atTop
101937            (nhds (observerProj d x i))) :=
101938    ⟨fun p => light_crosses_without_loss p,
101939     fun p => light_inverts_the_gradient_preserving_structure d p,
101940     fun A => decided_iff_block d A,
101941     boundary_witnessed_statically β d h0,
101942     fun x i => flow_delivers_to_the_observer hβ d hd x i⟩
101943  
101944  end
101945  
101946  end TGLExt
101947  ''',
101948      "TGLExt/RhoPlusPClosure.lean":
101949  r'''import TGLExt.LightIsJ
101950  
101951  set_option autoImplicit false
101952  set_option linter.unusedSectionVars false
101953  set_option maxHeartbeats 1000000
101954  
101955  /-!
101956  # O FECHAMENTO ρ+p: a identidade de fundo da TGL como fluido
101957    [TGLExt — v154, a derivação do operador (08/08/2026)]
101958  
101959  O operador: "δρ_TGL = β(δρ + δp) — a resposta da TGL é LOCAL, acoplada à
101960  soma ρ+p do setor que a produz, não um δw." A consequência algébrica,
101961  verificada numericamente na sessão de 08/08 (resíduo 2,2e-16): com
101962  p_r = ρ_r/3 (radiação), p_m = 0 (matéria) e p_Λ = −ρ_Λ (vácuo),
101963  
101964    ρ_TGL = β(ρ+p) = β[(4/3)ρ_r + ρ_m]   —   ρ_Λ CANCELA EXATO.
101965  
101966  E o fundo total: H² ∝ (1+4β/3)ρ_r + (1+β)ρ_m + ρ_Λ — a TGL no fundo não é
101967  modelo novo; é um ponto no plano (N_eff, ω_c) que todo pipeline de CMB já
101968  sabe percorrer. [Crédito: a forma ρ+p é derivação do operador, 08/08/2026.]
101969  
101970  * ★★ `lambda_drops_out` — O VÁCUO NÃO PAGA: ρ_Λ + p_Λ = 0 — o setor w=−1
101971    é invisível ao acoplamento ρ+p;
101972  * ★★★ `closure_identity` — A IDENTIDADE DO FECHAMENTO: β·Σ(ρ_i+p_i) =
101973    β[(4/3)ρ_r + ρ_m] — exata, para quaisquer densidades;
101974  * ★★ `hubble_form` — A FORMA DO FUNDO: ρ_total + ρ_TGL =
101975    (1+4β/3)ρ_r + (1+β)ρ_m + ρ_Λ — o reescalonamento que o CMB já mede;
101976  * `w_bounds` — a face algébrica da equação de estado efetiva: com
101977    p_T = (β/3)(4/3)ρ_r, w_T = p_T/ρ_T ∈ [0, 1/3]; w_T = 1/3 no domínio da
101978    radiação (ρ_m=0) e w_T = 0 no da matéria (ρ_r=0) — a conservação FORÇA
101979    a interpolação (versão dinâmica verificada no módulo);
101980  * ★★★ `the_background_closure` — a síntese em um teorema.
101981  
101982  Honestidades: esta é a face ALGÉBRICA [REAL]; a versão dinâmica
101983  (p_T = −β·ṗ/3H; w=0,3325→0,0014) e a validação em CAMB são do módulo
101984  [VERIFICADO 08/08]; a hipótese declarada é a não-troca de energia entre
101985  setores; o fechamento PERTURBATIVO segue INDETERMINADO — e é o próprio
101986  Lema 3 visto do lado do fluido. β jamais literal. O gate NÃO se move.
101987  -/
101988  
101989  namespace TGLExt
101990  
101991  noncomputable section
101992  
101993  /-- [KERNEL] ★★ O VÁCUO NÃO PAGA: para w = −1, ρ + p = 0 — o setor Λ é
101994      invisível ao acoplamento ρ+p. -/
101995  theorem lambda_drops_out (ρΛ : ℝ) : ρΛ + (-ρΛ) = 0 := by ring
101996  
101997  /-- [KERNEL] ★★★ A IDENTIDADE DO FECHAMENTO: com p_r = ρ_r/3, p_m = 0 e
101998      p_Λ = −ρ_Λ, a soma β·Σ(ρ_i+p_i) fecha EXATA em β[(4/3)ρ_r + ρ_m] —
101999      ρ_Λ cancela, para quaisquer densidades. -/
102000  theorem closure_identity (β ρr ρm ρΛ : ℝ) :
````
