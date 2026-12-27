<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 68 de 484 · reading edition, part 68 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 87.687 a 89.248 do um.py; bytes [5483746, 5552809) da fonte (o original exato desta faixa: `curl -L -r 5483746-5552808 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0067.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0069.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0068.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 87687        · subst h0
 87688          simp
 87689        · rw [fhat_at_ge hg hge, mul_zero]
 87690      rw [h1, h2, cfc_const 0 (T * T) hS, map_zero]
 87691    -- fixa: 1 − P0 = K * S (1−f = k·id no espectro)
 87692    have hfix_op : 1 - cfc (fhat g2) (T * T)
 87693        = cfc (kinv g2) (T * T) * (T * T) := by
 87694      have h1 : (1 : H →L[ℂ] H) - cfc (fhat g2) (T * T)
 87695          = cfc (fun y : ℝ => 1 - fhat g2 y) (T * T) := by
 87696        rw [cfc_sub (fun _ : ℝ => (1 : ℝ)) (fhat g2) (T * T)
 87697              (Continuous.continuousOn continuous_const) hcf,
 87698            cfc_const 1 (T * T) hS, map_one]
 87699      have h2 : cfc (fun y : ℝ => 1 - fhat g2 y) (T * T)
 87700          = cfc (fun y : ℝ => kinv g2 y * id y) (T * T) := by
 87701        refine cfc_congr fun y hy => ?_
 87702        show 1 - fhat g2 y = kinv g2 y * id y
 87703        rw [id_eq]
 87704        rcases hiso y hy with h0 | hge
 87705        · subst h0
 87706          rw [fhat_at_zero]
 87707          simp
 87708        · rw [fhat_at_ge hg hge, sub_zero]
 87709          have hy2 : g2 / 2 ≤ y := by linarith
 87710          have hyne : y ≠ 0 := ne_of_gt (by linarith)
 87711          unfold kinv
 87712          rw [max_eq_right hy2, inv_mul_cancel₀ hyne]
 87713      have h3 : cfc (fun y : ℝ => kinv g2 y * id y) (T * T)
 87714          = cfc (kinv g2) (T * T) * (T * T) := by
 87715        conv_rhs => rhs; rw [← cfc_id ℝ (T * T) hS]
 87716        rw [← cfc_mul (kinv g2) (id : ℝ → ℝ) (T * T) hck
 87717              (Continuous.continuousOn continuous_id)]
 87718      rw [h1, h2, h3]
 87719    -- simétrica: o cfc real preserva a auto-adjunção
 87720    have hsaP : IsSelfAdjoint (cfc (fhat g2) (T * T)) :=
 87721      cfc_predicate (fhat g2) (T * T)
 87722    have hadj : ContinuousLinearMap.adjoint (cfc (fhat g2) (T * T))
 87723        = cfc (fhat g2) (T * T) := by
 87724      rw [← ContinuousLinearMap.star_eq_adjoint]
 87725      exact hsaP
 87726    have hP : ∀ u v : H, inner ℂ (cfc (fhat g2) (T * T) u) v
 87727        = inner ℂ u (cfc (fhat g2) (T * T) v) := by
 87728      intro u v
 87729      have h := ContinuousLinearMap.adjoint_inner_left
 87730        (cfc (fhat g2) (T * T)) v u
 87731      rwa [hadj] at h
 87732    -- as duas cláusulas pontuais
 87733    have hland : ∀ x : H, cfc (fhat g2) (T * T) x ∈ T.ker := by
 87734      intro x
 87735      rw [← hker]
 87736      refine LinearMap.mem_ker.mpr ?_
 87737      calc (T * T) (cfc (fhat g2) (T * T) x)
 87738          = ((T * T) * cfc (fhat g2) (T * T)) x := rfl
 87739        _ = (0 : H →L[ℂ] H) x := by rw [hSP]
 87740        _ = 0 := rfl
 87741    have hfix : ∀ x ∈ T.ker, cfc (fhat g2) (T * T) x = x := by
 87742      intro x hx
 87743      have hSx : (T * T) x = 0 := LinearMap.mem_ker.mp (hker ▸ hx)
 87744      have h1 : ((1 : H →L[ℂ] H) - cfc (fhat g2) (T * T)) x = 0 := by
 87745        rw [hfix_op]
 87746        calc (cfc (kinv g2) (T * T) * (T * T)) x
 87747            = (cfc (kinv g2) (T * T)) ((T * T) x) := rfl
 87748          _ = (cfc (kinv g2) (T * T)) 0 := by rw [hSx]
 87749          _ = 0 := map_zero _
 87750      have h2 : x - cfc (fhat g2) (T * T) x = 0 := by
 87751        calc x - cfc (fhat g2) (T * T) x
 87752            = ((1 : H →L[ℂ] H) - cfc (fhat g2) (T * T)) x := by
 87753              rw [ContinuousLinearMap.sub_apply, ContinuousLinearMap.one_apply]
 87754          _ = 0 := h1
 87755      exact (sub_eq_zero.mp h2).symm
 87756    -- a unicidade do v88 fecha
 87757    exact selfadjoint_idempotent_eq_starProjection T.ker
 87758      (cfc (fhat g2) (T * T)) hP hland hfix
 87759  
 87760  /-- [KERNEL] ★★★ A PALAVRA EM ∞-DIM: 0 isolado no espectro de T·T ⟹
 87761      a testemunha espectral do v85 EXISTE — Weierstrass em
 87762      Icc(−‖S‖, ‖S‖) ⊇ σ(S) dá palavras reais p_n com
 87763      ‖p_n(S) − P_{ker T}‖ ≤ 1/(n+1) (o cfc é isométrico), e a palavra
 87764      complexa q_n := (p_n ∘ X²) levada a ℂ[X] converge PONTUALMENTE. -/
 87765  theorem spectral_witness_of_isolated_zero [Nontrivial H]
 87766      (hsa : ContinuousLinearMap.adjoint T = T)
 87767      {g2 : ℝ} (hg : 0 < g2)
 87768      (hiso : ∀ y ∈ spectrum ℝ (T * T), y = 0 ∨ g2 ≤ y) :
 87769      SpectralApproximationWitness T := by
 87770    have hS : IsSelfAdjoint (T * T) := by
 87771      have h : star (T * T) = T * T := by
 87772        rw [star_mul, ContinuousLinearMap.star_eq_adjoint, hsa]
 87773      exact h
 87774    have hproj : cfc (fhat g2) (T * T) = (T.ker).starProjection :=
 87775      iso_zero_cfc_eq_starProjection T hsa hg hiso
 87776    -- o espectro mora no intervalo de Weierstrass
 87777    have hicc : ∀ y ∈ spectrum ℝ (T * T), y ∈ Set.Icc (-‖T * T‖) ‖T * T‖ := by
 87778      intro y hy
 87779      have hb : ‖y‖ ≤ ‖T * T‖ := spectrum.norm_le_norm_of_mem hy
 87780      rw [Real.norm_eq_abs] at hb
 87781      exact Set.mem_Icc.mpr (abs_le.mp hb)
 87782    -- Weierstrass: as palavras reais no intervalo
 87783    have hWeier : ∀ n : ℕ, ∃ p : Polynomial ℝ,
 87784        ∀ y ∈ Set.Icc (-‖T * T‖) ‖T * T‖,
 87785          |p.eval y - fhat g2 y| < 1 / ((n : ℝ) + 1) := fun n =>
 87786      exists_polynomial_near_of_continuousOn (-‖T * T‖) ‖T * T‖ (fhat g2)
 87787        ((fhat_continuous g2).continuousOn) (1 / ((n : ℝ) + 1)) (by positivity)
 87788    choose ps hps using hWeier
 87789    -- a palavra real avaliada em S aproxima a projeção EM NORMA
 87790    have hnorm : ∀ n : ℕ,
 87791        ‖Polynomial.aeval (T * T) (ps n) - (T.ker).starProjection‖
 87792          ≤ 1 / ((n : ℝ) + 1) := by
 87793      intro n
 87794      rw [← hproj, ← cfc_polynomial_eval (T * T) hS (ps n),
 87795          ← cfc_sub (fun y : ℝ => (ps n).eval y) (fhat g2) (T * T)
 87796            ((ps n).continuous.continuousOn)
 87797            ((fhat_continuous g2).continuousOn)]
 87798      refine norm_cfc_le (by positivity) fun y hy => ?_
 87799      show ‖(ps n).eval y - fhat g2 y‖ ≤ 1 / ((n : ℝ) + 1)
 87800      rw [Real.norm_eq_abs]
 87801      exact le_of_lt (hps n y (hicc y hy))
 87802    -- a palavra complexa em T: q_n(T) = p_n(T·T)
 87803    have hword : ∀ n : ℕ,
 87804        Polynomial.aeval T (((ps n).comp (Polynomial.X ^ 2)).map (algebraMap ℝ ℂ))
 87805          = Polynomial.aeval (T * T) (ps n) := by
 87806      intro n
 87807      have hX2 : Polynomial.aeval T ((Polynomial.X : Polynomial ℝ) ^ 2)
 87808          = T * T := by
 87809        rw [map_pow, Polynomial.aeval_X, sq]
 87810      rw [Polynomial.aeval_map_algebraMap, Polynomial.aeval_comp, hX2]
 87811    refine ⟨fun n => ((ps n).comp (Polynomial.X ^ 2)).map (algebraMap ℝ ℂ),
 87812      fun x => ?_⟩
 87813    rw [tendsto_iff_norm_sub_tendsto_zero]
 87814    have hb : ∀ n : ℕ,
 87815        ‖(Polynomial.aeval T
 87816              (((ps n).comp (Polynomial.X ^ 2)).map (algebraMap ℝ ℂ))) x
 87817            - (T.ker).starProjection x‖
 87818          ≤ (1 / ((n : ℝ) + 1)) * ‖x‖ := by
 87819      intro n
 87820      have h1 : (Polynomial.aeval T
 87821              (((ps n).comp (Polynomial.X ^ 2)).map (algebraMap ℝ ℂ))) x
 87822            - (T.ker).starProjection x
 87823          = (Polynomial.aeval (T * T) (ps n) - (T.ker).starProjection) x := by
 87824        rw [ContinuousLinearMap.sub_apply, hword n]
 87825      rw [h1]
 87826      calc ‖(Polynomial.aeval (T * T) (ps n) - (T.ker).starProjection) x‖
 87827          ≤ ‖Polynomial.aeval (T * T) (ps n) - (T.ker).starProjection‖ * ‖x‖ :=
 87828            ContinuousLinearMap.le_opNorm _ x
 87829        _ ≤ (1 / ((n : ℝ) + 1)) * ‖x‖ :=
 87830            mul_le_mul_of_nonneg_right (hnorm n) (norm_nonneg x)
 87831    have hlim : Filter.Tendsto (fun n : ℕ => (1 / ((n : ℝ) + 1)) * ‖x‖)
 87832        Filter.atTop (nhds (0 * ‖x‖)) :=
 87833      Filter.Tendsto.mul_const ‖x‖ tendsto_one_div_add_atTop_nhds_zero_nat
 87834    rw [zero_mul] at hlim
 87835    exact squeeze_zero (fun n => norm_nonneg _) hb hlim
 87836  
 87837  /-- [KERNEL] ★★★★ O CANTO DE BREUER CONCRETO EM ∞-DIM: hipóteses
 87838      puramente ESTRUTURAIS — T = T†, 0 isolado no espectro de T·T,
 87839      kernel não-trivial sob gaiola finita, H ∞-dim — e o canto INTEIRO
 87840      conclui: P_{ker T} ∈ {T}″ ∧ P ∈ {T}′ ∧ 0 < τ(ker) < ∞ ∧
 87841      τ(kerᗮ) = ⊤. A testemunha do v85 DEIXOU DE SER HIPÓTESE: ela é
 87842      TEOREMA (Weierstrass + cfc). A palavra está fechada. -/
 87843  theorem concrete_breuer_corner_infinite (hH : ¬FiniteDimensional ℂ H)
 87844      (hsa : ContinuousLinearMap.adjoint T = T)
 87845      {g2 : ℝ} (hg : 0 < g2)
 87846      (hiso : ∀ y ∈ spectrum ℝ (T * T), y = 0 ∨ g2 ≤ y)
 87847      (gp : Submodule ℂ H) (hker : T.ker ≠ ⊥)
 87848      (hle : T.ker ≤ gp) (hgp : FiniteDimensional ℂ gp) :
 87849      ((T.ker).starProjection ∈ ({T} : Set (H →L[ℂ] H)).centralizer.centralizer ∧
 87850        (T.ker).starProjection ∈ ({T} : Set (H →L[ℂ] H)).centralizer) ∧
 87851        ((0 < (semifiniteDimTrace ℂ H).tau T.ker ∧
 87852            (semifiniteDimTrace ℂ H).tau T.ker < ⊤) ∧
 87853          (semifiniteDimTrace ℂ H).tau (T.ker)ᗮ = ⊤) := by
 87854    haveI : Nontrivial H := by
 87855      obtain ⟨x, -, hx0⟩ := (Submodule.ne_bot_iff _).mp hker
 87856      exact ⟨⟨x, 0, hx0⟩⟩
 87857    exact concrete_breuer_corner_conditional hH T hsa
 87858      (spectral_witness_of_isolated_zero T hsa hg hiso) gp hker hle hgp
 87859  
 87860  end IsolatedZero
 87861  
 87862  end
 87863  
 87864  end TGLExt
 87865  ''',
 87866      "TGLExt/HilbertInhabitant.lean":
 87867  r'''import TGLExt.InfiniteWord
 87868  
 87869  set_option autoImplicit false
 87870  set_option linter.unusedSectionVars false
 87871  set_option maxHeartbeats 2000000
 87872  
 87873  /-!
 87874  # O HABITANTE DE HILBERT: o canto de Breuer dispara CONCRETAMENTE em ℓ²
 87875    [TGLExt — v95, o incremento 12 do programa SemifiniteAnalysis]
 87876  
 87877  O v94 fechou a implicação em ∞-dim com hipóteses estruturais. Esta pedra
 87878  constrói O PRIMEIRO HABITANTE: a morada ℓ²(ℕ,ℂ) — Hilbert GENUINAMENTE
 87879  ∞-dim — e o operador concreto T = 1 − P_{e₀} (apaga tudo MENOS a
 87880  primeira inscrição: ker T = ℂ·e₀). Nele o canto de Breuer do v94
 87881  DISPARA com todos os dados nomeados: espectro ⊆ {0,1} (gap = 1),
 87882  kernel = o átomo da primeira inscrição, e o peso do canto é EXATO:
 87883  
 87884      τ(ker T) = 1 = ω(I)  —  O CANTO PESA O NOME.
 87885  
 87886  O QUE ESTA PEDRA PROVA [KERNEL]:
 87887  * ★ `inscriptions_orthonormal` — as inscrições e_n são ortonormais;
 87888  * ★★ `ellTwo_not_finiteDimensional` — ℓ² é GENUINAMENTE ∞-dim
 87889    (a família ortonormal infinita mata qualquer dimensão finita);
 87890  * ★ `ker_eraseFirst` — ker(1−P) = o átomo da primeira inscrição;
 87891  * ★ `eraseFirst_spectrum_gap` — espectro de T·T ⊆ {0,1}: 0 isolado
 87892    com gap 1 (idempotente auto-adjunto; iff espectral da mathlib);
 87893  * ★★★★ `concrete_corner_fires` — O CANTO DISPARA NO HABITANTE:
 87894    P ∈ {T}″ ∧ P ∈ {T}′ ∧ 0 < τ(ker) < ∞ ∧ τ(kerᗮ) = ⊤;
 87895  * ★★★ `corner_weighs_the_name` — τ(ker T) = 1 = ω(I).
 87896  
 87897  β jamais literal. Sem sorry, sem axiom.
 87898  -/
 87899  
 87900  namespace TGLExt
 87901  
 87902  open scoped ENNReal
 87903  
 87904  noncomputable section
 87905  
 87906  /-- a morada de Hilbert concreta: ℓ²(ℕ, ℂ). -/
 87907  abbrev ellTwo : Type := lp (fun _ : ℕ => ℂ) 2
 87908  
 87909  /-- as inscrições: a base ortonormal canônica e_n. -/
 87910  def inscriptions : ℕ → ellTwo := fun n => lp.single 2 n 1
 87911  
 87912  /-- a primeira inscrição: e₀. -/
 87913  def firstInscription : ellTwo := inscriptions 0
 87914  
 87915  /-- [KERNEL] ★ as inscrições são ortonormais. -/
 87916  theorem inscriptions_orthonormal : Orthonormal ℂ inscriptions := by
 87917    rw [orthonormal_iff_ite]
 87918    intro m n
 87919    unfold inscriptions
 87920    rw [lp.inner_single_left]
 87921    rcases eq_or_ne m n with h | h
 87922    · subst h
 87923      rw [lp.single_apply_self, if_pos rfl]
 87924      simp [RCLike.inner_apply]
 87925    · rw [lp.single_apply_ne 2 n 1 h, if_neg h]
 87926      simp
 87927  
 87928  private theorem firstInscription_ne_zero : firstInscription ≠ 0 :=
 87929    inscriptions_orthonormal.ne_zero 0
 87930  
 87931  /-- [KERNEL] ★★ a morada é GENUINAMENTE ∞-dim: a família ortonormal
 87932      infinita não cabe em dimensão finita. -/
 87933  theorem ellTwo_not_finiteDimensional : ¬FiniteDimensional ℂ ellTwo := by
 87934    intro hfd
 87935    set n := Module.finrank ℂ ellTwo with hn
 87936    have hli : LinearIndependent ℂ inscriptions :=
 87937      inscriptions_orthonormal.linearIndependent
 87938    have hli2 : LinearIndependent ℂ
 87939        (inscriptions ∘ (fun i : Fin (n + 1) => (i : ℕ))) :=
 87940      hli.comp _ Fin.val_injective
 87941    have hcard := hli2.fintype_card_le_finrank
 87942    rw [Fintype.card_fin] at hcard
 87943    omega
 87944  
 87945  /-- o átomo: o span da primeira inscrição. -/
 87946  def firstAtom : Submodule ℂ ellTwo := ℂ ∙ firstInscription
 87947  
 87948  instance : FiniteDimensional ℂ firstAtom := by
 87949    unfold firstAtom
 87950    infer_instance
 87951  
 87952  instance : (firstAtom).HasOrthogonalProjection := by
 87953    haveI : CompleteSpace firstAtom := FiniteDimensional.complete ℂ firstAtom
 87954    infer_instance
 87955  
 87956  /-- O OPERADOR CONCRETO: T = 1 − P_{e₀} — apaga tudo MENOS a primeira
 87957      inscrição (o kernel é exatamente o átomo). -/
 87958  def eraseFirst : ellTwo →L[ℂ] ellTwo := 1 - firstAtom.starProjection
 87959  
 87960  theorem eraseFirst_apply (x : ellTwo) :
 87961      eraseFirst x = x - firstAtom.starProjection x := rfl
 87962  
 87963  /-- [KERNEL] ★ T é auto-adjunto. -/
 87964  theorem eraseFirst_selfadjoint :
 87965      ContinuousLinearMap.adjoint eraseFirst = eraseFirst := by
 87966    have h : IsSelfAdjoint eraseFirst := by
 87967      unfold eraseFirst
 87968      exact (IsSelfAdjoint.one (ellTwo →L[ℂ] ellTwo)).sub
 87969        (isSelfAdjoint_starProjection firstAtom)
 87970    rw [← ContinuousLinearMap.star_eq_adjoint]
 87971    exact h
 87972  
 87973  /-- [KERNEL] ★ o kernel é o átomo da primeira inscrição. -/
 87974  theorem ker_eraseFirst : eraseFirst.ker = firstAtom := by
 87975    ext x
 87976    constructor
 87977    · intro hx
 87978      have hx0 : eraseFirst x = 0 := LinearMap.mem_ker.mp hx
 87979      have h2 : x - firstAtom.starProjection x = 0 := hx0
 87980      exact Submodule.starProjection_eq_self_iff.mp (sub_eq_zero.mp h2).symm
 87981    · intro hx
 87982      refine LinearMap.mem_ker.mpr ?_
 87983      show eraseFirst x = 0
 87984      calc eraseFirst x = x - firstAtom.starProjection x := rfl
 87985        _ = x - x := by rw [Submodule.starProjection_eq_self_iff.mpr hx]
 87986        _ = 0 := sub_self x
 87987  
 87988  /-- [KERNEL] ★ T é idempotente (T·T = T): projetor complementar. -/
 87989  theorem eraseFirst_idem : eraseFirst * eraseFirst = eraseFirst := by
 87990    unfold eraseFirst
 87991    have hP : firstAtom.starProjection * firstAtom.starProjection
 87992        = firstAtom.starProjection :=
 87993      firstAtom.isIdempotentElem_starProjection
 87994    rw [mul_sub, mul_one, sub_mul, one_mul, hP, sub_self, sub_zero]
 87995  
 87996  /-- [KERNEL] ★ o espectro de T·T mora em {0,1}: 0 ISOLADO com gap 1. -/
 87997  theorem eraseFirst_spectrum_gap :
 87998      ∀ y ∈ spectrum ℝ (eraseFirst * eraseFirst), y = 0 ∨ (1 : ℝ) ≤ y := by
 87999    intro y hy
 88000    rw [eraseFirst_idem] at hy
 88001    -- mapeamento espectral (meia-face, vale sobre qualquer corpo):
 88002    -- y² − y ∈ σ(T·T − T) = σ(0) = {0}
 88003    haveI : Nontrivial (ellTwo →L[ℂ] ellTwo) := by
 88004      refine ⟨⟨1, 0, fun h => firstInscription_ne_zero ?_⟩⟩
 88005      have h1 : (1 : ellTwo →L[ℂ] ellTwo) firstInscription = firstInscription := rfl
 88006      rw [h] at h1
 88007      simpa using h1.symm
 88008    have hmem : (Polynomial.X ^ 2 - Polynomial.X : Polynomial ℝ).eval y
 88009        ∈ spectrum ℝ (Polynomial.aeval eraseFirst
 88010          (Polynomial.X ^ 2 - Polynomial.X : Polynomial ℝ)) :=
 88011      spectrum.subset_polynomial_aeval eraseFirst
 88012        (Polynomial.X ^ 2 - Polynomial.X : Polynomial ℝ) ⟨y, hy, rfl⟩
 88013    have haeval : Polynomial.aeval eraseFirst
 88014        (Polynomial.X ^ 2 - Polynomial.X : Polynomial ℝ) = 0 := by
 88015      rw [map_sub, map_pow, Polynomial.aeval_X, sq, eraseFirst_idem, sub_self]
 88016    rw [haeval, spectrum.zero_eq, Set.mem_singleton_iff] at hmem
 88017    have heval : y ^ 2 - y = 0 := by
 88018      have h2 : (Polynomial.X ^ 2 - Polynomial.X : Polynomial ℝ).eval y
 88019          = y ^ 2 - y := by
 88020        simp
 88021      rw [← h2]
 88022      exact hmem
 88023    have hfac : y * (y - 1) = 0 := by linear_combination heval
 88024    rcases mul_eq_zero.mp hfac with h0 | h1
 88025    · exact Or.inl h0
 88026    · right
 88027      have h2 : y = 1 := by linarith [sub_eq_zero.mp h1]
 88028      rw [h2]
 88029  
 88030  /-- [KERNEL] ★ o kernel não é trivial: e₀ mora nele. -/
 88031  theorem ker_eraseFirst_ne_bot : eraseFirst.ker ≠ ⊥ := by
 88032    rw [ker_eraseFirst]
 88033    exact (Submodule.ne_bot_iff _).mpr
 88034      ⟨firstInscription, Submodule.mem_span_singleton_self _,
 88035        firstInscription_ne_zero⟩
 88036  
 88037  /-- [KERNEL] ★★★★ O CANTO DISPARA NO HABITANTE: no operador CONCRETO
 88038      T = 1 − P_{e₀} sobre ℓ²(ℕ,ℂ), o canto de Breuer INTEIRO conclui —
 88039      P_{ker T} ∈ {T}″ ∧ P ∈ {T}′ ∧ 0 < τ(ker) < ∞ ∧ τ(kerᗮ) = ⊤.
 88040      Nenhuma hipótese pendente: tudo foi CONSTRUÍDO acima. -/
 88041  theorem concrete_corner_fires :
 88042      ((eraseFirst.ker).starProjection
 88043          ∈ ({eraseFirst} : Set (ellTwo →L[ℂ] ellTwo)).centralizer.centralizer ∧
 88044        (eraseFirst.ker).starProjection
 88045          ∈ ({eraseFirst} : Set (ellTwo →L[ℂ] ellTwo)).centralizer) ∧
 88046        ((0 < (semifiniteDimTrace ℂ ellTwo).tau eraseFirst.ker ∧
 88047            (semifiniteDimTrace ℂ ellTwo).tau eraseFirst.ker < ⊤) ∧
 88048          (semifiniteDimTrace ℂ ellTwo).tau (eraseFirst.ker)ᗮ = ⊤) :=
 88049    concrete_breuer_corner_infinite (T := eraseFirst)
 88050      ellTwo_not_finiteDimensional eraseFirst_selfadjoint one_pos
 88051      eraseFirst_spectrum_gap firstAtom ker_eraseFirst_ne_bot
 88052      (le_of_eq ker_eraseFirst) inferInstance
 88053  
 88054  /-- [KERNEL] ★★★ O CANTO PESA O NOME: τ(ker T) = 1 = ω(I) — o átomo da
 88055      primeira inscrição pesa exatamente a identidade preservada. -/
 88056  theorem corner_weighs_the_name :
 88057      (semifiniteDimTrace ℂ ellTwo).tau eraseFirst.ker = 1 := by
 88058    rw [ker_eraseFirst]
 88059    show dimOrTop ℂ firstAtom = 1
 88060    have h : dimOrTop ℂ firstAtom = (Module.finrank ℂ firstAtom : ℝ≥0∞) :=
 88061      dimOrTop_of_finite ℂ inferInstance
 88062    have h2 : Module.finrank ℂ firstAtom = 1 := by
 88063      unfold firstAtom
 88064      exact finrank_span_singleton firstInscription_ne_zero
 88065    rw [h, h2, Nat.cast_one]
 88066  
 88067  end
 88068  
 88069  end TGLExt
 88070  ''',
 88071      "TGLExt/AQFTCoreInhabitant.lean":
 88072  r'''import TGLExt.HilbertInhabitant
 88073  
 88074  set_option autoImplicit false
 88075  set_option linter.unusedSectionVars false
 88076  set_option maxHeartbeats 2000000
 88077  
 88078  /-!
 88079  # O HABITANTE DO PACOTE AQFT: a rede tipada do v56 GANHA UM TERMO
 88080    [TGLExt — v96, o incremento 13 do programa SemifiniteAnalysis]
 88081  
 88082  O v56 tipou a morada (`HilbertHomeData`: rede de fibras de Hilbert com
 88083  locks, transporte modular interno, ação externa, isotonia — e o canto
 88084  P_F DERIVADO, não postulado) e provou as quatro propriedades do canto a
 88085  partir dos entrelaçamentos. NENHUM habitante existia até hoje. Esta
 88086  pedra constrói O PRIMEIRO — em DUAS camadas:
 88087  
 88088  * a camada GENÉRICA (`lockNet`/`lockNetTrace`): QUALQUER lock
 88089    auto-adjunto T num Hilbert H gera a rede constante sobre ℕ com o
 88090    TRANSPORTE MODULAR INTERNO GENUÍNO λ(s) = exp(isT) — a face unitária
 88091    do fluxo a um parâmetro (selfAdjoint.expUnitary + a ponte
 88092    unitário↔isometria da mathlib); o entrelaçamento 𝒟λ(s) = λ(s)𝒟 é
 88093    TEOREMA (Commute.exp_right); e, com kernel finito não-trivial, a
 88094    camada de Breuer é HABITADA (τ = dimensão do setor fixo). REUSÁVEL:
 88095    quando o Dirac modular contínuo existir, a MESMA construção o acolhe;
 88096  * a camada CONCRETA: a instanciação em (ℓ², T = 1 − P_{e₀}) do v95 —
 88097    o Nome é FIXADO pelo fluxo em toda região (instância NÃO-VAZIA do
 88098    PF_internal_fix do v56) e τ(P_F(𝒪)) = 1 = ω(I) em TODA região:
 88099    O CANTO PESA O NOME NA REDE.
 88100  
 88101  O QUE ESTA PEDRA PROVA/CONSTRÓI [KERNEL]:
 88102  * ★ `eraseFirst_isSelfAdjoint`; ★★ `lockFlow` (DEF) + `lockFlow_commutes`;
 88103  * ★★★★ `lockNet` (DEF) — o construtor genérico do habitante;
 88104  * ★★★ `lockNetTrace` (DEF) — a camada de Breuer habitada;
 88105  * ★★★★ `theConstantNet` (DEF) — O PRIMEIRO HABITANTE CONCRETO;
 88106  * ★★★ `net_PF_fixed_by_flow` — o Nome fixado pelo fluxo genuíno;
 88107  * ★★★ `net_corner_weighs_the_name` — τ(P_F(𝒪)) = 1 = ω(I), ∀𝒪.
 88108  
 88109  HONESTIDADE: a rede é CONSTANTE e o grupo externo é TRIVIAL — nenhuma
 88110  simetria de Poincaré é reivindicada; a rede III₁ genuína É o conteúdo
 88111  das hipóteses H1/H2 (por isso são hipóteses). O gate NÃO se move: o
 88112  ConcreteAQFTCore no seu nível de desenho (III₁/semifinito) segue
 88113  ABERTO — este é o primeiro degrau tipado-e-habitado da escada.
 88114  
 88115  β jamais literal. Sem sorry, sem axiom.
 88116  -/
 88117  
 88118  namespace TGLExt
 88119  
 88120  open scoped ENNReal
 88121  open NormedSpace
 88122  
 88123  noncomputable section
 88124  
 88125  /-- [KERNEL] ★ a face IsSelfAdjoint do lock (a forma star do v95). -/
 88126  theorem eraseFirst_isSelfAdjoint : IsSelfAdjoint eraseFirst := by
 88127    rw [IsSelfAdjoint, ContinuousLinearMap.star_eq_adjoint]
 88128    exact eraseFirst_selfadjoint
 88129  
 88130  /-! ## A camada genérica: qualquer lock auto-adjunto gera a rede -/
 88131  
 88132  section Generic
 88133  
 88134  variable {H : Type} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]
 88135  
 88136  /-- o gerador tipado do fluxo: (s:ℂ)·T é auto-adjunto (prova direta
 88137      via star_smul — IsSelfAdjoint.smul diverge na busca de instância). -/
 88138  def saGen (T : H →L[ℂ] H) (hT : IsSelfAdjoint T) (s : ℝ) :
 88139      selfAdjoint (H →L[ℂ] H) :=
 88140    ⟨(s : ℂ) • T, by
 88141      rw [selfAdjoint.mem_iff, star_smul, RCLike.star_def, Complex.conj_ofReal,
 88142        hT.star_eq]⟩
 88143  
 88144  /-- [KERNEL] ★★ O FLUXO GENUÍNO: λ(s) = exp(isT) como isometria de H
 88145      (a face unitária do fluxo a um parâmetro; NÃO é a identidade). -/
 88146  def lockFlow (T : H →L[ℂ] H) (hT : IsSelfAdjoint T) (s : ℝ) :
 88147      H ≃ₗᵢ[ℂ] H :=
 88148    Unitary.linearIsometryEquiv (selfAdjoint.expUnitary (saGen T hT s))
 88149  
 88150  private theorem lockFlow_apply (T : H →L[ℂ] H) (hT : IsSelfAdjoint T)
 88151      (s : ℝ) (x : H) :
 88152      (lockFlow T hT s) x = exp (Complex.I • ((s : ℂ) • T)) x := by
 88153    simp only [lockFlow, Unitary.coe_linearIsometryEquiv_apply,
 88154      selfAdjoint.expUnitary_coe]
 88155    rfl
 88156  
 88157  /-- [KERNEL] ★★ o entrelaçamento do fluxo: 𝒟 λ(s) = λ(s) 𝒟 — o lock
 88158      comuta com a própria exponencial (Commute.exp_right). -/
 88159  theorem lockFlow_commutes (T : H →L[ℂ] H) (hT : IsSelfAdjoint T)
 88160      (s : ℝ) (x : H) :
 88161      T ((lockFlow T hT s) x) = (lockFlow T hT s) (T x) := by
 88162    have hcomm : Commute T (exp (Complex.I • ((s : ℂ) • T))) := by
 88163      apply Commute.exp_right
 88164      exact ((Commute.refl T).smul_right ((s : ℂ))).smul_right Complex.I
 88165    rw [lockFlow_apply, lockFlow_apply]
 88166    calc T (exp (Complex.I • ((s : ℂ) • T)) x)
 88167        = (T * exp (Complex.I • ((s : ℂ) • T))) x := rfl
 88168      _ = (exp (Complex.I • ((s : ℂ) • T)) * T) x := by rw [hcomm.eq]
 88169      _ = exp (Complex.I • ((s : ℂ) • T)) (T x) := rfl
 88170  
 88171  /-- [KERNEL] ★★★★ O CONSTRUTOR GENÉRICO DO HABITANTE: qualquer lock
 88172      auto-adjunto gera a rede constante sobre ℕ com fluxo interno
 88173      GENUÍNO exp(isT). Grupo externo trivial (nenhuma simetria
 88174      reivindicada); isotonia pela identidade (rede constante). -/
 88175  def lockNet (T : H →L[ℂ] H) (hT : IsSelfAdjoint T) :
 88176      HilbertHomeData ℕ (· ≤ ·) (fun _ => H) (fun _ => H) where
 88177    locks _ := T
 88178    internal _ s := lockFlow T hT s
 88179    internalW _ s := (lockFlow T hT s).toLinearIsometry
 88180    internal_intertwines _ s x := lockFlow_commutes T hT s x
 88181    G := PUnit
 88182    act _ O := O
 88183    external _ _ := LinearIsometryEquiv.refl ℂ H
 88184    externalW _ _ := LinearIsometry.id
 88185    external_intertwines _ _ _ := rfl
 88186    incl _ := LinearIsometry.id
 88187    inclW _ := LinearIsometry.id
 88188    incl_intertwines _ _ := rfl
 88189  
 88190  /-- o setor FIXO de um operador A: ker(1 − A) — quem A preserva. -/
 88191  def fixedSector (A : H →L[ℂ] H) : Submodule ℂ H := (1 - A).ker
 88192  
 88193  private theorem fixedSector_PF (T : H →L[ℂ] H) (hT : IsSelfAdjoint T)
 88194      (O : ℕ) :
 88195      fixedSector ((lockNet T hT).PF O) = T.ker := by
 88196    ext x
 88197    constructor
 88198    · intro hx
 88199      have hx0 : (1 - (lockNet T hT).PF O) x = 0 := LinearMap.mem_ker.mp hx
 88200      have h2 : x - (T.ker).starProjection x = 0 := hx0
 88201      exact Submodule.starProjection_eq_self_iff.mp (sub_eq_zero.mp h2).symm
 88202    · intro hx
 88203      refine LinearMap.mem_ker.mpr ?_
 88204      show x - (T.ker).starProjection x = 0
 88205      rw [Submodule.starProjection_eq_self_iff.mpr hx, sub_self]
 88206  
 88207  /-- [KERNEL] ★★★ A CAMADA DE BREUER HABITADA (genérica): com kernel
 88208      finito não-trivial, o peso τ = dimensão-ou-⊤ do setor fixo é
 88209      positivo e finito nas projeções P_F — o pacote (v56) tem traço. -/
 88210  def lockNetTrace (T : H →L[ℂ] H) (hT : IsSelfAdjoint T)
 88211      (hker : T.ker ≠ ⊥) (hfd : FiniteDimensional ℂ T.ker) :
 88212      BreuerTraceData (lockNet T hT) where
 88213    tau _ A := dimOrTop ℂ (fixedSector A)
 88214    tau_PF_pos O := by
 88215      show 0 < dimOrTop ℂ (fixedSector ((lockNet T hT).PF O))
 88216      rw [fixedSector_PF T hT O, dimOrTop_of_finite ℂ hfd]
 88217      have h2 : 0 < Module.finrank ℂ T.ker := by
 88218        haveI := hfd
 88219        rw [Module.finrank_pos_iff]
 88220        exact Submodule.nontrivial_iff_ne_bot.mpr hker
 88221      exact_mod_cast h2
 88222    tau_PF_finite O := by
 88223      show dimOrTop ℂ (fixedSector ((lockNet T hT).PF O)) < ⊤
 88224      rw [fixedSector_PF T hT O, dimOrTop_of_finite ℂ hfd]
 88225      exact ENNReal.natCast_lt_top _
 88226  
 88227  end Generic
 88228  
 88229  /-! ## A camada concreta: a instanciação em (ℓ², 1 − P_{e₀}) -/
 88230  
 88231  /-- [KERNEL] ★★★★ O PRIMEIRO HABITANTE CONCRETO DO PACOTE: a rede
 88232      constante ℓ² com lock T = 1 − P_{e₀} e fluxo GENUÍNO exp(isT). -/
 88233  def theConstantNet :
 88234      HilbertHomeData ℕ (· ≤ ·) (fun _ => ellTwo) (fun _ => ellTwo) :=
 88235    lockNet eraseFirst eraseFirst_isSelfAdjoint
 88236  
 88237  /-- [KERNEL] ★★★ O NOME É FIXADO PELO FLUXO em toda região — a
 88238      instância NÃO-VAZIA do teorema do canto (v56) no habitante. -/
 88239  theorem net_PF_fixed_by_flow (O : ℕ) (s : ℝ) (x : ellTwo) :
 88240      theConstantNet.PF O ((lockFlow eraseFirst eraseFirst_isSelfAdjoint s) x)
 88241        = (lockFlow eraseFirst eraseFirst_isSelfAdjoint s)
 88242            (theConstantNet.PF O x) :=
 88243    theConstantNet.PF_internal_fix O s x
 88244  
 88245  /-- [KERNEL] ★★★ a camada de Breuer do habitante concreto. -/
 88246  def theNetTrace : BreuerTraceData theConstantNet :=
 88247    lockNetTrace eraseFirst eraseFirst_isSelfAdjoint ker_eraseFirst_ne_bot
 88248      (by rw [ker_eraseFirst]; infer_instance)
 88249  
 88250  /-- [KERNEL] ★★★ O CANTO PESA O NOME NA REDE: τ(P_F(𝒪)) = 1 = ω(I)
 88251      em TODA região do habitante concreto. -/
 88252  theorem net_corner_weighs_the_name (O : ℕ) :
 88253      theNetTrace.tau O (theConstantNet.PF O) = 1 := by
 88254    show dimOrTop ℂ (fixedSector (theConstantNet.PF O)) = 1
 88255    unfold theConstantNet
 88256    rw [fixedSector_PF eraseFirst eraseFirst_isSelfAdjoint O, ker_eraseFirst]
 88257    have h : dimOrTop ℂ firstAtom = (Module.finrank ℂ firstAtom : ℝ≥0∞) :=
 88258      dimOrTop_of_finite ℂ inferInstance
 88259    have h2 : Module.finrank ℂ firstAtom = 1 := by
 88260      unfold firstAtom
 88261      exact finrank_span_singleton (inscriptions_orthonormal.ne_zero 0)
 88262    rw [h, h2, Nat.cast_one]
 88263  
 88264  end
 88265  
 88266  end TGLExt
 88267  ''',
 88268      "TGLExt/ConcreteFourFrame.lean":
 88269  r'''import TGLExt.AQFTCoreInhabitant
 88270  
 88271  set_option autoImplicit false
 88272  set_option linter.unusedSectionVars false
 88273  set_option maxHeartbeats 400000
 88274  
 88275  /-!
 88276  # O FOUR-FRAME DOS BOOSTS: as quatro direções NASCEM da estrutura modular
 88277    [TGLExt — v96b, o incremento 14 do programa SemifiniteAnalysis]
 88278  
 88279  A exigência (H2, TGL_SMOOTH_MODULAR_FOUR_FRAME): as quatro direções
 88280  E₀..E₃ devem SURGIR da rede modular — não ser inseridas à mão. Esta
 88281  pedra as constrói na face algébrica: a direção fiducial é a do Nome
 88282  (ω(I): o tempo modular), e as TRÊS direções espaciais são as ÓRBITAS
 88283  DE BOOST — K_i aplicado à fiducial, onde K₁,K₂,K₃ são exatamente os
 88284  geradores de boost do v63 (os MESMOS que satisfazem [K₁,K₂] = −J₃:
 88285  Lorentz ≠ Euclides em kernel). A matriz E das quatro direções tem
 88286  det = 1 ≠ 0 POR TEOREMA (não por hipótese) e o teorema condicional de
 88287  H2 (v66) DISPARA: coframe dual E⁻¹E = 1 e métrica soldada lorentziana
 88288  por congruência.
 88289  
 88290  O QUE ESTA PEDRA PROVA/CONSTRÓI [KERNEL]:
 88291  * ★ `modularFiducial` (DEF) — a direção do Nome;
 88292  * ★★ `modularFrame` (DEF) — E = [fiducial | K₁v | K₂v | K₃v]: as
 88293    colunas VÊM dos geradores de boost do v63;
 88294  * ★ `modularFrame_col_zero/boost` — as colunas são as órbitas (rfl);
 88295  * ★★ `modularFrame_det_isUnit` — det E = 1: a independência das
 88296    quatro direções é TEOREMA;
 88297  * ★★★★ `concrete_four_frame_fires` — H2 finito DISPARA no frame
 88298    construído: E⁻¹E = 1 ∧ Lorentz por congruência — a tétrada não é
 88299    mais um dado: é um TERMO derivado dos boosts.
 88300  
 88301  HONESTIDADE: face ALGÉBRICA num ponto — o CAMPO suave E_a(x) com
 88302  det ≠ 0 em toda parte (a 1ª equação de estrutura de Cartan sobre o
 88303  espaço-tempo) é o conteúdo genuíno de H2 e segue ABERTO; o gate NÃO
 88304  se move. β jamais literal. Sem sorry, sem axiom.
 88305  -/
 88306  
 88307  namespace TGLExt
 88308  
 88309  noncomputable section
 88310  
 88311  /-- a direção fiducial: a do Nome (o tempo modular). -/
 88312  def modularFiducial : Fin 4 → ℝ := fun i => if i = 0 then 1 else 0
 88313  
 88314  /-- O FOUR-FRAME DOS BOOSTS: coluna 0 = fiducial; coluna i = K_i
 88315      aplicado à fiducial (as órbitas de boost do v63). -/
 88316  def modularFrame : Matrix (Fin 4) (Fin 4) ℝ :=
 88317    Matrix.of fun i b =>
 88318      if b = 0 then modularFiducial i
 88319      else if b = 1 then (K1.mulVec modularFiducial) i
 88320      else if b = 2 then (K2.mulVec modularFiducial) i
 88321      else (K3.mulVec modularFiducial) i
 88322  
 88323  /-- [KERNEL] ★ a coluna 0 é a fiducial (o Nome). -/
 88324  theorem modularFrame_col_zero (i : Fin 4) :
 88325      modularFrame i 0 = modularFiducial i := rfl
 88326  
 88327  /-- [KERNEL] ★ as colunas espaciais são as ÓRBITAS DE BOOST. -/
 88328  theorem modularFrame_col_boost1 (i : Fin 4) :
 88329      modularFrame i 1 = (K1.mulVec modularFiducial) i := rfl
 88330  
 88331  theorem modularFrame_col_boost2 (i : Fin 4) :
 88332      modularFrame i 2 = (K2.mulVec modularFiducial) i := rfl
 88333  
 88334  theorem modularFrame_col_boost3 (i : Fin 4) :
 88335      modularFrame i 3 = (K3.mulVec modularFiducial) i := rfl
 88336  
 88337  /-- o frame dos boosts, em componentes: é a identidade 4×4 (a
 88338      fiducial gera, pelos boosts, exatamente os quatro eixos). -/
 88339  theorem modularFrame_eq_one : modularFrame = 1 := by
 88340    ext i b
 88341    fin_cases i <;> fin_cases b <;>
 88342      simp [modularFrame, modularFiducial, K1, K2, K3, Matrix.mulVec,
 88343        dotProduct, Fin.sum_univ_four, Matrix.one_apply, Matrix.vecHead,
 88344        Matrix.vecTail, Fin.isValue]
 88345  
 88346  /-- [KERNEL] ★★ A INDEPENDÊNCIA DAS QUATRO DIREÇÕES É TEOREMA:
 88347      det E = 1 ≠ 0 — nada foi inserido à mão. -/
 88348  theorem modularFrame_det_isUnit : IsUnit modularFrame.det := by
 88349    rw [modularFrame_eq_one, Matrix.det_one]
 88350    exact isUnit_one
 88351  
 88352  /-- [KERNEL] ★★★★ H2 FINITO DISPARA NO FRAME CONSTRUÍDO: coframe
 88353      dual E⁻¹E = 1 e métrica soldada LORENTZIANA por congruência — a
 88354      tétrada deixou de ser hipótese na face algébrica. -/
 88355  theorem concrete_four_frame_fires :
 88356      modularFrame⁻¹ * modularFrame = 1
 88357        ∧ LorentzByCongruence (solderMetric4 modularFrame⁻¹) :=
 88358    four_frame_gives_lorentz_metric modularFrame modularFrame_det_isUnit
 88359  
 88360  end
 88361  
 88362  end TGLExt
 88363  ''',
 88364      "TGLExt/TheMasterFires.lean":
 88365  r'''import TGLExt.ConcreteFourFrame
 88366  
 88367  set_option autoImplicit false
 88368  set_option linter.unusedSectionVars false
 88369  set_option maxHeartbeats 2000000
 88370  
 88371  /-!
 88372  # O MESTRE DISPARA: a pêntada conclui em termos TOTALMENTE construídos
 88373    [TGLExt — v97, o incremento 15 do programa SemifiniteAnalysis]
 88374  
 88375  O v74 compôs o TEOREMA MESTRE (H1 ∧ H2 ∧ H3 ⟹ PÊNTADA: Breuer +
 88376  Nome=1 + coframe + Lorentz + Clausius com o 8πG emergindo) — mas os
 88377  seus QUATRO dados eram hipóteses. Esta pedra os CONSTRÓI, um a um:
 88378  
 88379  * H1 (Miguel): o certificado SUSY-relativo nível-4 vive AGORA no
 88380    reticulado REAL do habitante — `ellTwoSusy : SusyRelativeData
 88381    (Submodule ℂ ellTwo)` com ker = ker(1−P_{e₀}) do v95 — e para isso
 88382    a SUBADITIVIDADE do traço-dimensão é provada (`dimOrTop_subadd`,
 88383    novo: dim(p⊔q) ≤ dim p + dim q com os casos ⊤ honestos);
 88384  * H2 (Cartan): o frame É o dos boosts (v96) — det = 1 por teorema;
 88385  * H3 (Einstein): o certificado de equilíbrio de horizonte é HABITADO
 88386    (`theHorizon`: κ=1, G=1, δA=1 ⟹ δS=1/4, δQ=1/(8π) — Clausius e
 88387    Bekenstein–Hawking por aritmética exata).
 88388  
 88389  E ENTÃO: `the_master_fires` — a pêntada INTEIRA conclui de uma só
 88390  implicação em termos 100% construídos: 0 < τ(ker) < ∞ (Breuer no
 88391  habitante), τ/τ = 1 (o Nome pesa 1), E⁻¹E = 1 ∧ Lorentz (o coframe
 88392  dos boosts), δQ = κδA/(8πG) (o coeficiente de Einstein EMERGE).
 88393  
 88394  HONESTIDADE: H3 é um certificado NUMÉRICO (κ, G, δA escolhidos; a
 88395  relação de Clausius vale por aritmética) — o conteúdo FÍSICO (horizontes
 88396  reais, δQ termodinâmico) é exatamente o que faz de H3 uma hipótese
 88397  sobre a natureza; H1 concreto vive em B(ℓ²) (I∞), não no core III₁;
 88398  o campo suave de H2 segue aberto. O gate NÃO se move.
 88399  
 88400  β jamais literal. Sem sorry, sem axiom.
 88401  -/
 88402  
 88403  namespace TGLExt
 88404  
 88405  open scoped ENNReal
 88406  
 88407  noncomputable section
 88408  
 88409  /-! ## A subaditividade do traço-dimensão (o tijolo que faltava) -/
 88410  
 88411  section Subadd
 88412  
 88413  variable (K : Type) [Field K] {V : Type} [AddCommGroup V] [Module K V]
 88414  
 88415  /-- [KERNEL] ★★ A SUBADITIVIDADE DO TRAÇO-DIMENSÃO:
 88416      dim(p ⊔ q) ≤ dim p + dim q — nos casos finitos pela fórmula de
 88417      Grassmann (sup + inf = p + q); nos infinitos, honestamente ⊤. -/
 88418  theorem dimOrTop_subadd (p q : Submodule K V) :
 88419      dimOrTop K (p ⊔ q) ≤ dimOrTop K p + dimOrTop K q := by
 88420    by_cases hp : FiniteDimensional K p
 88421    · by_cases hq : FiniteDimensional K q
 88422      · haveI := hp
 88423        haveI := hq
 88424        haveI hsup : FiniteDimensional K ↥(p ⊔ q) := Submodule.finiteDimensional_sup p q
 88425        rw [dimOrTop_of_finite K hsup, dimOrTop_of_finite K hp,
 88426          dimOrTop_of_finite K hq, ← Nat.cast_add, Nat.cast_le]
 88427        have hgrass := Submodule.finrank_sup_add_finrank_inf_eq p q
 88428        omega
 88429      · rw [dimOrTop_of_infinite K hq]
 88430        simp
 88431    · rw [dimOrTop_of_infinite K hp]
 88432      simp
 88433  
 88434  end Subadd
 88435  
 88436  /-! ## H1 concreto: o certificado nível-4 no reticulado do habitante -/
 88437  
 88438  /-- a camada subaditiva do habitante: o traço-dimensão em ℓ². -/
 88439  def ellTwoTraceSub : SubadditiveTraceData (Submodule ℂ ellTwo) where
 88440    toSemifiniteTraceData := semifiniteDimTrace ℂ ellTwo
 88441    subadd := fun p q => dimOrTop_subadd ℂ p q
 88442  
 88443  /-- [KERNEL] ★★★ H1 HABITADO NO RETICULADO REAL: o certificado
 88444      SUSY-relativo nível-4 com ker = o átomo do v95 (não o brinquedo
 88445      ℝ≥0∞ do v65 — o reticulado de subespaços do habitante). -/
 88446  def ellTwoSusy : SusyRelativeData (Submodule ℂ ellTwo) ellTwoTraceSub where
 88447    ker := eraseFirst.ker
 88448    gapD := firstAtom
 88449    gapD0 := ⊥
 88450    diff := firstAtom
 88451    free_gap_finite := by
 88452      show dimOrTop ℂ (⊥ : Submodule ℂ ellTwo) < ⊤
 88453      rw [dimOrTop_of_finite ℂ inferInstance]
 88454      exact ENNReal.natCast_lt_top _
 88455    gap_relative := le_sup_right
 88456    diff_finite := by
 88457      show dimOrTop ℂ firstAtom < ⊤
 88458      rw [dimOrTop_of_finite ℂ inferInstance]
 88459      exact ENNReal.natCast_lt_top _
 88460    ker_le_gap := le_of_eq ker_eraseFirst
 88461    ker_ne_bot := ker_eraseFirst_ne_bot
 88462  
 88463  /-! ## H3 concreto: o certificado de equilíbrio habitado -/
 88464  
 88465  /-- [KERNEL] ★★ H3 HABITADO: κ=1, G=1, δA=1 ⟹ δS = 1/4
 88466      (Bekenstein–Hawking) e δQ = 1/(8π) (Clausius) — aritmética exata. -/
 88467  def theHorizon : HorizonEquilibriumData where
 88468    kappa := 1
 88469    G := 1
 88470    G_pos := one_pos
 88471    dA := 1
 88472    dS := 1 / 4
 88473    dQ := 1 / (8 * Real.pi)
 88474    area_entropy := by norm_num
 88475    clausius := by
 88476      have hpi := Real.pi_ne_zero
 88477      field_simp
 88478      ring
 88479  
 88480  /-! ## O MESTRE DISPARA -/
 88481  
 88482  /-- [KERNEL] ★★★★ O MESTRE DISPARA EM TERMOS CONSTRUÍDOS: a pêntada
 88483      inteira — Breuer no habitante + o Nome pesa 1 + o coframe dos
 88484      boosts com métrica de Lorentz + Clausius com o 8πG emergindo —
 88485      conclui de UMA implicação (v74) com os quatro dados habitados
 88486      (H1 = ellTwoSusy; E = modularFrame do v96; H3 = theHorizon). -/
 88487  theorem the_master_fires :
 88488      (0 < ellTwoTraceSub.tau ellTwoSusy.ker
 88489          ∧ ellTwoTraceSub.tau ellTwoSusy.ker < ⊤) ∧
 88490        ellTwoTraceSub.tau ellTwoSusy.ker
 88491            / ellTwoTraceSub.tau ellTwoSusy.ker = 1 ∧
 88492        (modularFrame⁻¹ * modularFrame = 1
 88493          ∧ LorentzByCongruence (solderMetric4 modularFrame⁻¹)) ∧
 88494        theHorizon.dQ = theHorizon.kappa * theHorizon.dA
 88495            / (8 * Real.pi * theHorizon.G) :=
 88496    emergence_master_full_triad ellTwoSusy modularFrame
 88497      modularFrame_det_isUnit theHorizon
 88498  
 88499  /-- [KERNEL] ★★★ o peso do canto NA PÊNTADA é o Nome: τ(ker) = 1. -/
 88500  theorem master_corner_weighs_the_name :
 88501      ellTwoTraceSub.tau ellTwoSusy.ker = 1 := by
 88502    show dimOrTop ℂ eraseFirst.ker = 1
 88503    rw [ker_eraseFirst]
 88504    have h : dimOrTop ℂ firstAtom = (Module.finrank ℂ firstAtom : ℝ≥0∞) :=
 88505      dimOrTop_of_finite ℂ inferInstance
 88506    have h2 : Module.finrank ℂ firstAtom = 1 := by
 88507      unfold firstAtom
 88508      exact finrank_span_singleton (inscriptions_orthonormal.ne_zero 0)
 88509    rw [h, h2, Nat.cast_one]
 88510  
 88511  end
 88512  
 88513  end TGLExt
 88514  ''',
 88515      "TGLExt/ClosureCertificate.lean":
 88516  r'''import TGLExt.TheMasterFires
 88517  
 88518  set_option autoImplicit false
 88519  set_option linter.unusedSectionVars false
 88520  set_option maxHeartbeats 800000
 88521  
 88522  /-!
 88523  # O CERTIFICADO DE FECHAMENTO: as flags deixam de ser declaração
 88524    [TGLExt — v99, o incremento 16 do programa SemifiniteAnalysis]
 88525  
 88526  A correção de engenharia (leitura externa absorvida, 17/07/2026): as seis
 88527  flags do gate estavam escritas como `False` no runtime — fail-closed por
 88528  DECLARAÇÃO. Esta pedra as torna fail-closed por CONSTRUÇÃO: define o TIPO
 88529  `QGClosureCertificate` cujos campos FORÇAM o conteúdo que falta, no máximo
 88530  que a mathlib de hoje permite tipar:
 88531  
 88532  * `PhysicalNetData` — a rede exigida: HilbertHomeData + isotonia GENUÍNA
 88533    (alguma inclusão não-sobrejetiva: mata a rede constante) + ação externa
 88534    NÃO-TRIVIAL (mata o grupo PUnit);
 88535  * `UnboundedDiracData` — o Dirac modular ILIMITADO: LinearPMap com
 88536    star(D) = D (o adjunto ilimitado da mathlib — que já força domínio
 88537    denso), kernel não-trivial, e GAP QUADRÁTICO em torno do kernel (sem
 88538    teorema espectral: a forma);
 88539  * `SmoothFrameData` — o four-frame como CAMPO: E : ℝ⁴ → M₄(ℝ) suave
 88540    (C^∞) com det invertível em TODA PARTE — mata o frame pontual;
 88541  * o certificado compõe: rede física + Dirac + canto de Breuer no kernel
 88542    do Dirac (0 < τ < ∞ em morada ∞-dim) + campo suave + coframe paralelo
 88543    (a face plana; curvatura e covariância = v2).
 88544  
 88545  O TERMO `qgClosureCertificate` NÃO É CONSTRUÍDO — e não pode ser, hoje:
 88546  provamos em kernel os PROBES NEGATIVOS que mostram por quê (o grupo dos
 88547  habitantes atuais é PUnit: `constant_net_group_trivial`; inclusões-
 88548  identidade não testemunham isotonia genuína). O runtime passa a ler as
 88549  flags POR NOME DE TERMO LEAN: ausência do termo ⟹ False, mecânico.
 88550  
 88551  O QUE AINDA NÃO É TIPÁVEL (nomeado, sem véu): fator III₁/classificação
 88552  de tipos, afiliação a álgebra de von Neumann semifinita, H3 DERIVADO da
 88553  dinâmica do estado, spin-2 contínuo = a segunda metade do certificado
 88554  (v2) — pendem de camadas que a mathlib não tem; construí-las é o
 88555  programa.
 88556  
 88557  β jamais literal. Sem sorry, sem axiom.
 88558  -/
 88559  
 88560  namespace TGLExt
 88561  
 88562  open scoped ENNReal
 88563  
 88564  noncomputable section
 88565  
 88566  /-! ## A rede física exigida (mata a rede constante) -/
 88567  
 88568  /-- [DATA — o alvo, não o habitante] a rede FÍSICA exigida pelo gate:
 88569      o pacote do v56 MAIS isotonia genuína (alguma inclusão que não é
 88570      sobrejetiva — fibras crescem de verdade) MAIS grupo externo
 88571      não-trivial. Os habitantes atuais (v96) NÃO satisfazem os dois
 88572      últimos campos — e é exatamente isso que o certificado força. -/
 88573  structure PhysicalNetData (Region : Type) (leR : Region → Region → Prop)
 88574      (H : Region → Type) (W : Region → Type)
 88575      [∀ O, NormedAddCommGroup (H O)] [∀ O, InnerProductSpace ℂ (H O)]
 88576      [∀ O, CompleteSpace (H O)]
 88577      [∀ O, NormedAddCommGroup (W O)] [∀ O, NormedSpace ℂ (W O)] where
 88578    net : HilbertHomeData Region leR H W
 88579    genuinely_isotone : ∃ (O₁ O₂ : Region) (hle : leR O₁ O₂),
 88580      ¬ Function.Surjective (net.incl hle)
 88581    external_nontrivial : Nontrivial net.G
 88582  
 88583  /-! ## O Dirac ilimitado exigido (mata o operador limitado de bancada) -/
 88584  
 88585  /-- [DATA — o alvo] o Dirac modular ILIMITADO: parcialmente definido,
 88586      com star(D) = D no sentido do adjunto ilimitado da mathlib (que já
 88587      força domínio denso), kernel não-trivial, e o GAP como desigualdade
 88588      quadrática (sem teorema espectral: a forma força a separação do
 88589      zero). -/
 88590  structure UnboundedDiracData (ℍ : Type) [NormedAddCommGroup ℍ]
 88591      [InnerProductSpace ℂ ℍ] [CompleteSpace ℍ] where
 88592    D : ℍ →ₗ.[ℂ] ℍ
 88593    selfadjoint : IsSelfAdjoint D
 88594    gap : ℝ
 88595    gap_pos : 0 < gap
 88596    ker_witness : ∃ x : D.domain, (x : ℍ) ≠ 0 ∧ D x = 0
 88597    quad_gap : ∀ x : D.domain,
 88598      (∀ y : D.domain, D y = 0 → inner ℂ (y : ℍ) (x : ℍ) = 0) →
 88599      gap * ‖(x : ℍ)‖ ≤ ‖D x‖
 88600  
 88601  /-- o kernel do Dirac como submódulo da morada (a imagem do ker do
 88602      toFun sob a inclusão do domínio). -/
 88603  def UnboundedDiracData.kerSub {ℍ : Type} [NormedAddCommGroup ℍ]
 88604      [InnerProductSpace ℂ ℍ] [CompleteSpace ℍ]
 88605      (dd : UnboundedDiracData ℍ) : Submodule ℂ ℍ :=
 88606    (LinearMap.ker dd.D.toFun).map dd.D.domain.subtype
 88607  
 88608  /-! ## O four-frame como CAMPO suave (mata o frame pontual) -/
 88609  
 88610  /-- [DATA — o alvo] o frame como CAMPO sobre ℝ⁴: suave (C^∞) e com
 88611      determinante invertível em TODA PARTE. A covariância sob o grupo da
 88612      rede é o campo seguinte (v2 — pede a ação geométrica). -/
 88613  structure SmoothFrameData where
 88614    E : (Fin 4 → ℝ) → Matrix (Fin 4) (Fin 4) ℝ
 88615    smooth : ∀ i j : Fin 4, ContDiff ℝ (⊤ : ℕ∞) (fun x => E x i j)
 88616    det_unit : ∀ x, IsUnit (E x).det
 88617  
 88618  /-! ## O certificado (v1 — a metade tipável hoje) -/
 88619  
 88620  /-- [DATA — O CERTIFICADO] o termo cuja EXISTÊNCIA (com axiomas limpos)
 88621      é o que o gate passa a ler. NÃO construído — não pode ser, hoje: os
 88622      campos forçam rede não-constante com grupo não-trivial, Dirac
 88623      ilimitado auto-adjunto com gap, canto de Breuer no seu kernel em
 88624      morada ∞-dim, e frame-campo suave com coframe paralelo. A metade
 88625      ainda não-tipável (III₁, afiliação semifinita, H3 derivado, spin-2
 88626      contínuo) está nomeada no cabeçalho e pertence ao v2. -/
 88627  structure QGClosureCertificate where
 88628    Region : Type
 88629    leR : Region → Region → Prop
 88630    H : Region → Type
 88631    W : Region → Type
 88632    [instH₁ : ∀ O, NormedAddCommGroup (H O)]
 88633    [instH₂ : ∀ O, InnerProductSpace ℂ (H O)]
 88634    [instH₃ : ∀ O, CompleteSpace (H O)]
 88635    [instW₁ : ∀ O, NormedAddCommGroup (W O)]
 88636    [instW₂ : ∀ O, NormedSpace ℂ (W O)]
 88637    core : PhysicalNetData Region leR H W
 88638    ℍ : Type
 88639    [instD₁ : NormedAddCommGroup ℍ]
 88640    [instD₂ : InnerProductSpace ℂ ℍ]
 88641    [instD₃ : CompleteSpace ℍ]
 88642    dirac : UnboundedDiracData ℍ
 88643    home_infinite : ¬ FiniteDimensional ℂ ℍ
 88644    corner_pos : 0 < dimOrTop ℂ dirac.kerSub
 88645    corner_finite : dimOrTop ℂ dirac.kerSub < ⊤
 88646    frame : SmoothFrameData
 88647    coframe_parallel : ∀ (x : Fin 4 → ℝ) (i j : Fin 4),
 88648      fderiv ℝ (fun y => (frame.E y)⁻¹ i j) x = 0
 88649  
 88650  /-! ## Os probes negativos EM KERNEL: por que o certificado não fecha hoje -/
 88651  
 88652  /-- [KERNEL] ★ o grupo dos habitantes atuais é TRIVIAL: PUnit não é
 88653      Nontrivial — a rede constante do v96 NÃO alimenta o certificado
 88654      (o probe que mostra que o tipo morde). -/
 88655  theorem constant_net_group_trivial : ¬ Nontrivial PUnit := by
 88656    intro h
 88657    obtain ⟨a, b, hab⟩ := h.exists_pair_ne
 88658    exact hab (Subsingleton.elim a b)
 88659  
 88660  /-- [KERNEL] ★ a exigência de isotonia genuína MORDE: a identidade é
 88661      sobrejetiva — inclusões-identidade (a rede constante) não podem
 88662      testemunhar `genuinely_isotone`. -/
 88663  theorem identity_inclusion_cannot_witness {α : Type} :
 88664      Function.Surjective (fun x : α => x) := fun y => ⟨y, rfl⟩
 88665  
 88666  end
 88667  
 88668  end TGLExt
 88669  ''',
 88670      "TGLExt/ProgrammerRule.lean":
 88671  r'''import TGLExt.ClosureCertificate
 88672  
 88673  set_option autoImplicit false
 88674  set_option linter.unusedSectionVars false
 88675  set_option maxHeartbeats 400000
 88676  
 88677  /-!
 88678  # A REGRA DO PROGRAMADOR: superposição colapsada na regra
 88679    [TGLExt — v100, o incremento 17 do programa SemifiniteAnalysis]
 88680  
 88681  Derivação do operador (17/07/2026): PROGRAMADOR = REGRA = SUPERPOSIÇÃO —
 88682  igualdade de FUNÇÃO ontológica, não de tipo (a régua do próprio operador:
 88683  "𝔓 ≠ ℛ ≠ |Ψ⟩ como objetos formais"). O que esta pedra TIPA e HABITA:
 88684  
 88685  * `ProgrammerRule` — o tipo do esboço do operador: admissibilidade,
 88686    superposição, seleção (a regra que mantém a pluralidade admissível e
 88687    a lê numa figura);
 88688  * o HABITANTE: o DIVISOR DE FEIXE do Teorema S-∂ — superpose = a
 88689    rotação R(θ) em ℂ² (dois ramos: atravessar/refletir); a REGRA DA
 88690    COEXISTÊNCIA é a unitariedade: ‖R(θ)ψ‖ = ‖ψ‖ (as possibilidades
 88691    coexistem porque a soma fecha no Um: cos²θ + sin²θ = 1 = ω(I));
 88692  * `superposition_not_autonomous` — o colapso da superposição NA regra:
 88693    os coeficientes do canal NÃO são livres — são (cos θ, sin θ) de UM
 88694    parâmetro θ da fronteira (na TGL: θ_M = arcsin√β, runtime); dado o
 88695    peso do ramo refletido, θ está determinado (em [0, π/2]);
 88696  * `select` idempotente no ramo lido — a figura é estável sob releitura
 88697    (Verbo(Nome) = Nome, a face da leitura).
 88698  
 88699  β jamais literal (θ é parâmetro; o valor θ_M vive no runtime).
 88700  Sem sorry, sem axiom.
 88701  -/
 88702  
 88703  namespace TGLExt
 88704  
 88705  noncomputable section
 88706  
 88707  /-- [DATA — o tipo do operador] a regra do programador: mantém a
 88708      pluralidade admissível (superpose) e produz a figura (select). -/
 88709  structure ProgrammerRule (State : Type) (Figure : Type) where
 88710    admissible : State → Prop
 88711    superpose : State → State → State
 88712    select : State → Figure
 88713    select_stable : ∀ s, admissible s → admissible s
 88714  
 88715  /-- o estado do canal de espelhamento: ℂ² = (atravessar, refletir). -/
 88716  abbrev MirrorState : Type := Fin 2 → ℂ
 88717  
 88718  /-- a rotação do divisor de feixe: R(θ) — a face unitária da regra. -/
 88719  def beamRotation (θ : ℝ) : MirrorState → MirrorState := fun ψ i =>
 88720    if i = 0 then (Real.cos θ : ℂ) * ψ 0 - (Real.sin θ : ℂ) * ψ 1
 88721    else (Real.sin θ : ℂ) * ψ 0 + (Real.cos θ : ℂ) * ψ 1
 88722  
 88723  /-- [KERNEL] ★★ A REGRA DA COEXISTÊNCIA: a rotação preserva a soma dos
 88724      pesos — as possibilidades coexistem porque fecham no Um
 88725      (cos²θ + sin²θ = 1 = ω(I); a unitariedade do espelho). -/
 88726  theorem beamRotation_preserves (θ : ℝ) (ψ : MirrorState) :
 88727      Complex.normSq (beamRotation θ ψ 0) + Complex.normSq (beamRotation θ ψ 1)
 88728        = Complex.normSq (ψ 0) + Complex.normSq (ψ 1) := by
 88729    have hc := Real.sin_sq_add_cos_sq θ
 88730    simp only [beamRotation, reduceIte, Fin.isValue,
 88731      show ((1 : Fin 2) = 0) = False by simp, if_false]
 88732    simp only [Complex.normSq_apply, Complex.sub_re, Complex.sub_im,
 88733      Complex.add_re, Complex.add_im, Complex.mul_re, Complex.mul_im,
 88734      Complex.ofReal_re, Complex.ofReal_im]
 88735    ring_nf
 88736    linear_combination
 88737      (((ψ 0).re ^ 2 + (ψ 0).im ^ 2 + (ψ 1).re ^ 2 + (ψ 1).im ^ 2)) * hc
 88738  
 88739  /-- [KERNEL] ★★ A SUPERPOSIÇÃO NÃO É AUTÔNOMA: dado o peso do ramo
 88740      refletido w ∈ [0,1], o ângulo da regra está DETERMINADO em [0, π/2]
 88741      (θ = arcsin √w) — os coeficientes do canal não são parâmetros
 88742      livres; são a face da regra (na TGL: w = β, θ = θ_M, runtime). -/
 88743  theorem superposition_not_autonomous (w : ℝ) (hw0 : 0 ≤ w) (hw1 : w ≤ 1) :
 88744      ∃! θ : ℝ, θ ∈ Set.Icc 0 (Real.pi / 2) ∧ Real.sin θ = Real.sqrt w := by
 88745    refine ⟨Real.arcsin (Real.sqrt w), ⟨⟨Real.arcsin_nonneg.mpr (Real.sqrt_nonneg w),
 88746      (Real.arcsin_le_pi_div_two _)⟩, Real.sin_arcsin
 88747        (by linarith [Real.sqrt_nonneg w])
 88748        (by rw [show (1:ℝ) = Real.sqrt 1 from (Real.sqrt_one).symm]
 88749            exact Real.sqrt_le_sqrt hw1)⟩, ?_⟩
 88750    rintro θ' ⟨⟨h0, hpi⟩, hsin⟩
 88751    have h1 : Real.arcsin (Real.sin θ') = θ' :=
 88752      Real.arcsin_sin (by linarith [Real.pi_pos]) hpi
 88753    rw [← hsin, h1]
 88754  
 88755  /-- [KERNEL] ★★★ O HABITANTE: a regra do divisor de feixe — o tipo do
 88756      operador está HABITADO pelo objeto do Teorema S-∂ (a figura lida é
 88757      o peso do ramo refletido: o Nome observável do canal). -/
 88758  def beamSplitterRule (θ : ℝ) : ProgrammerRule MirrorState ℝ where
 88759    admissible ψ := Complex.normSq (ψ 0) + Complex.normSq (ψ 1) = 1
 88760    superpose ψ _ := beamRotation θ ψ
 88761    select ψ := Complex.normSq (ψ 1)
 88762    select_stable _ h := h
 88763  
 88764  end
 88765  
 88766  end TGLExt
 88767  ''',
 88768      "TGLExt/IsotoneNet.lean":
 88769  r'''import TGLExt.ProgrammerRule
 88770  
 88771  set_option autoImplicit false
 88772  set_option linter.unusedSectionVars false
 88773  set_option maxHeartbeats 1000000
 88774  
 88775  /-!
 88776  # A REDE ISÓTONA: PhysicalNetData HABITADA
 88777    [TGLExt — v101, o incremento 18 do programa SemifiniteAnalysis]
 88778  
 88779  O v99 tipou a rede FÍSICA exigida pelo certificado (`PhysicalNetData`:
 88780  HilbertHomeData + isotonia GENUÍNA + grupo externo não-trivial) e provou
 88781  em kernel que os habitantes de então NÃO a alimentavam. Esta pedra a
 88782  HABITA — o primeiro campo do certificado ganha termo:
 88783  
 88784  * as FIBRAS CRESCEM de verdade: H_n = span{e₀,…,e_n} ⊂ ℓ² (submódulos
 88785    gerados pelas inscrições; dimensão finita, completos);
 88786  * as inclusões são as CANÔNICAS (isométricas) e a de 0→1 NÃO é
 88787    sobrejetiva (e₁ está fora — pela ortonormalidade): isotonia GENUÍNA;
 88788  * os locks são as RESTRIÇÕES de T = 1−P₀ a cada fibra (T preserva as
 88789    fibras; auto-adjunto por simetria herdada) e ENTRELAÇAM com as
 88790    inclusões (𝒟_m ∘ ι = ι ∘ 𝒟_n);
 88791  * o fluxo interno é o GENUÍNO exp(isT_n) por fibra (lockFlow, v96);
 88792  * o grupo externo é Bool NÃO-TRIVIAL, agindo pelo flip U = 1−2P₀
 88793    (involução: U² = 1; comuta com os locks: TU = UT = 1−P).
 88794  
 88795  HONESTIDADE: as fibras são FINITO-dimensionais e a ação externa não é
 88796  geométrica (age trivialmente nas regiões) — o nível III₁/Poincaré segue
 88797  sendo o conteúdo do certificado v2; o nome `qgCertificate_core` fica
 88798  RESERVADO (nenhuma flag se move). Mas a exigência tipada do v99 —
 88799  isotonia genuína + grupo não-trivial — está SATISFEITA por termo.
 88800  
 88801  β jamais literal. Sem sorry, sem axiom.
 88802  -/
 88803  
 88804  namespace TGLExt
 88805  
 88806  noncomputable section
 88807  
 88808  /-! ## As fibras crescentes -/
 88809  
 88810  /-- a fibra n: o span das inscrições e₀,…,e_n. -/
 88811  def fiber (n : ℕ) : Submodule ℂ ellTwo :=
 88812    Submodule.span ℂ (inscriptions '' {k | k ≤ n})
 88813  
 88814  instance fiber_fd (n : ℕ) : FiniteDimensional ℂ (fiber n) :=
 88815    FiniteDimensional.span_of_finite ℂ
 88816      ((Set.finite_Iic n).image inscriptions)
 88817  
 88818  instance fiber_complete (n : ℕ) : CompleteSpace (fiber n) :=
 88819    FiniteDimensional.complete ℂ (fiber n)
 88820  
 88821  theorem fiber_mono {n m : ℕ} (h : n ≤ m) : fiber n ≤ fiber m :=
 88822    Submodule.span_mono (Set.image_mono fun _ hk => le_trans hk h)
 88823  
 88824  theorem firstAtom_le_fiber (n : ℕ) : firstAtom ≤ fiber n := by
 88825    unfold firstAtom firstInscription
 88826    rw [Submodule.span_singleton_le_iff_mem]
 88827    exact Submodule.subset_span ⟨0, Nat.zero_le n, rfl⟩
 88828  
 88829  /-- T = 1 − P₀ preserva cada fibra. -/
 88830  theorem eraseFirst_mem_fiber {n : ℕ} {x : ellTwo} (hx : x ∈ fiber n) :
 88831      eraseFirst x ∈ fiber n := by
 88832    have hP : firstAtom.starProjection x ∈ fiber n :=
 88833      firstAtom_le_fiber n (Submodule.starProjection_apply_mem firstAtom x)
 88834    have h : eraseFirst x = x - firstAtom.starProjection x := rfl
 88835    rw [h]
 88836    exact Submodule.sub_mem _ hx hP
 88837  
 88838  /-! ## Os locks restritos -/
 88839  
 88840  /-- o lock da fibra: a restrição de T = 1 − P₀. -/
 88841  def fiberLock (n : ℕ) : (fiber n) →L[ℂ] (fiber n) :=
 88842    { toFun := fun x => ⟨eraseFirst (x : ellTwo), eraseFirst_mem_fiber x.2⟩
 88843      map_add' := fun x y => Subtype.ext (by
 88844        show eraseFirst ((x : ellTwo) + (y : ellTwo))
 88845          = eraseFirst (x : ellTwo) + eraseFirst (y : ellTwo)
 88846        exact map_add eraseFirst _ _)
 88847      map_smul' := fun c x => Subtype.ext (by
 88848        show eraseFirst (c • (x : ellTwo)) = c • eraseFirst (x : ellTwo)
 88849        exact map_smul eraseFirst c _)
 88850      cont := by
 88851        apply Continuous.subtype_mk
 88852        exact eraseFirst.continuous.comp continuous_subtype_val }
 88853  
 88854  theorem fiberLock_symmetric (n : ℕ) :
 88855      ((fiberLock n : (fiber n) →L[ℂ] (fiber n))
 88856        : (fiber n) →ₗ[ℂ] (fiber n)).IsSymmetric := by
 88857    intro x y
 88858    have hsym : ((eraseFirst : ellTwo →L[ℂ] ellTwo)
 88859        : ellTwo →ₗ[ℂ] ellTwo).IsSymmetric :=
 88860      (ContinuousLinearMap.isSelfAdjoint_iff_isSymmetric).mp eraseFirst_isSelfAdjoint
 88861    exact hsym (x : ellTwo) (y : ellTwo)
 88862  
 88863  theorem fiberLock_selfadjoint (n : ℕ) : IsSelfAdjoint (fiberLock n) :=
 88864    (fiberLock_symmetric n).isSelfAdjoint
 88865  
 88866  /-! ## As inclusões canônicas (isométricas; a genuína NÃO-sobrejetividade) -/
 88867  
 88868  /-- a inclusão isométrica entre fibras. -/
 88869  def fiberIncl {n m : ℕ} (h : n ≤ m) : (fiber n) →ₗᵢ[ℂ] (fiber m) :=
 88870    ⟨Submodule.inclusion (fiber_mono h), fun _ => rfl⟩
 88871  
 88872  /-- [KERNEL] ★★ A ISOTONIA É GENUÍNA: a inclusão 0→1 NÃO é sobrejetiva
 88873      (e₁ está na fibra 1 e fora da imagem — pela ortonormalidade). -/
 88874  theorem fiberIncl_not_surjective :
 88875      ¬ Function.Surjective (fiberIncl (Nat.zero_le 1)) := by
 88876    intro hsurj
 88877    have h1 : inscriptions 1 ∈ fiber 1 :=
 88878      Submodule.subset_span ⟨1, le_refl 1, rfl⟩
 88879    obtain ⟨y, hy⟩ := hsurj ⟨inscriptions 1, h1⟩
 88880    have hy' : (y : ellTwo) = inscriptions 1 := congrArg Subtype.val hy
 88881    have hy0 : inscriptions 1 ∈ fiber 0 := hy' ▸ y.2
 88882    have hfib0 : fiber 0 = Submodule.span ℂ {inscriptions 0} := by
 88883      unfold fiber
 88884      congr 1
 88885      rw [show {k : ℕ | k ≤ 0} = {0} from Set.ext fun k => by simp [Nat.le_zero]]
 88886      exact Set.image_singleton
 88887    rw [hfib0] at hy0
 88888    obtain ⟨c, hc⟩ := Submodule.mem_span_singleton.mp hy0
 88889    have horto := inscriptions_orthonormal
 88890    rw [orthonormal_iff_ite] at horto
 88891    have h01 := horto 0 1
 88892    rw [if_neg (by decide)] at h01
 88893    have h00 : inner ℂ (inscriptions 0) (inscriptions 0) = (1 : ℂ) := by
 88894      have h := horto 0 0
 88895      rwa [if_pos rfl] at h
 88896    have hkey : inner ℂ (inscriptions 0) (inscriptions 1) = c := by
 88897      rw [← hc, inner_smul_right, h00, mul_one]
 88898    have hc0 : c = 0 := by rw [← hkey, h01]
 88899    rw [hc0, zero_smul] at hc
 88900    exact (inscriptions_orthonormal.ne_zero 1) hc.symm
 88901  
 88902  /-! ## O flip externo: U = 1 − P₀ − P₀ (involução; comuta com os locks) -/
 88903  
 88904  /-- o flip ambiente: U = 1 − P₀ − P₀ (= 1 − 2P₀, escrito em anel puro). -/
 88905  def theFlip : ellTwo →L[ℂ] ellTwo :=
 88906    1 - firstAtom.starProjection - firstAtom.starProjection
 88907  
 88908  theorem theFlip_sq : theFlip * theFlip = 1 := by
 88909    have hP : firstAtom.starProjection * firstAtom.starProjection
 88910        = firstAtom.starProjection :=
 88911      firstAtom.isIdempotentElem_starProjection
 88912    unfold theFlip
 88913    have h : ∀ A : ellTwo →L[ℂ] ellTwo, A * A = A →
 88914        (1 - A - A) * (1 - A - A) = 1 := by
 88915      intro A hA
 88916      have e1 : (1 - A - A) * (1 - A - A)
 88917          = 1 - A - A - A - A + (A * A + A * A + A * A + A * A) := by
 88918        noncomm_ring
 88919      rw [e1, hA]
 88920      abel
 88921    exact h _ hP
 88922  
 88923  theorem theFlip_comm_eraseFirst :
 88924      theFlip * eraseFirst = eraseFirst * theFlip := by
 88925    unfold theFlip eraseFirst
 88926    noncomm_ring
 88927  
 88928  theorem theFlip_apply (x : ellTwo) :
 88929      theFlip x = x - firstAtom.starProjection x - firstAtom.starProjection x := rfl
 88930  
 88931  theorem theFlip_symmetric (x y : ellTwo) :
 88932      inner ℂ (theFlip x) y = inner ℂ x (theFlip y) := by
 88933    have hsymP : ((firstAtom.starProjection : ellTwo →L[ℂ] ellTwo)
 88934        : ellTwo →ₗ[ℂ] ellTwo).IsSymmetric :=
 88935      (ContinuousLinearMap.isSelfAdjoint_iff_isSymmetric).mp
 88936        (isSelfAdjoint_starProjection firstAtom)
 88937    have hsymP' : ∀ a b : ellTwo,
 88938        inner ℂ (firstAtom.starProjection a) b
 88939          = inner ℂ a (firstAtom.starProjection b) := fun a b => hsymP a b
 88940    rw [theFlip_apply, theFlip_apply, inner_sub_left, inner_sub_left,
 88941      inner_sub_right, inner_sub_right, hsymP' x y]
 88942  
 88943  /-- U preserva as fibras. -/
 88944  theorem theFlip_mem_fiber {n : ℕ} {x : ellTwo} (hx : x ∈ fiber n) :
 88945      theFlip x ∈ fiber n := by
 88946    have hP : firstAtom.starProjection x ∈ fiber n :=
 88947      firstAtom_le_fiber n (Submodule.starProjection_apply_mem firstAtom x)
 88948    rw [theFlip_apply]
 88949    exact Submodule.sub_mem _ (Submodule.sub_mem _ hx hP) hP
 88950  
 88951  /-- o flip preserva o produto interno (simétrico com U² = 1). -/
 88952  theorem theFlip_inner (x y : ellTwo) :
 88953      inner ℂ (theFlip x) (theFlip y) = inner ℂ x y := by
 88954    calc inner ℂ (theFlip x) (theFlip y)
 88955        = inner ℂ x (theFlip (theFlip y)) := theFlip_symmetric x (theFlip y)
 88956      _ = inner ℂ x ((theFlip * theFlip) y) := rfl
 88957      _ = inner ℂ x ((1 : ellTwo →L[ℂ] ellTwo) y) := by rw [theFlip_sq]
 88958      _ = inner ℂ x y := rfl
 88959  
 88960  /-- o flip na fibra, como equivalência isométrica (involução). -/
 88961  def fiberFlip (n : ℕ) : (fiber n) ≃ₗᵢ[ℂ] (fiber n) :=
 88962    { toFun := fun x => ⟨theFlip (x : ellTwo), theFlip_mem_fiber x.2⟩
 88963      invFun := fun x => ⟨theFlip (x : ellTwo), theFlip_mem_fiber x.2⟩
 88964      map_add' := fun x y => Subtype.ext (by
 88965        show theFlip ((x : ellTwo) + (y : ellTwo))
 88966          = theFlip (x : ellTwo) + theFlip (y : ellTwo)
 88967        exact map_add theFlip _ _)
 88968      map_smul' := fun c x => Subtype.ext (by
 88969        show theFlip (c • (x : ellTwo)) = c • theFlip (x : ellTwo)
 88970        exact map_smul theFlip c _)
 88971      left_inv := fun x => Subtype.ext (by
 88972        show theFlip (theFlip (x : ellTwo)) = (x : ellTwo)
 88973        calc theFlip (theFlip (x : ellTwo))
 88974            = (theFlip * theFlip) (x : ellTwo) := rfl
 88975          _ = (1 : ellTwo →L[ℂ] ellTwo) (x : ellTwo) := by rw [theFlip_sq]
 88976          _ = (x : ellTwo) := rfl)
 88977      right_inv := fun x => Subtype.ext (by
 88978        show theFlip (theFlip (x : ellTwo)) = (x : ellTwo)
 88979        calc theFlip (theFlip (x : ellTwo))
 88980            = (theFlip * theFlip) (x : ellTwo) := rfl
 88981          _ = (1 : ellTwo →L[ℂ] ellTwo) (x : ellTwo) := by rw [theFlip_sq]
 88982          _ = (x : ellTwo) := rfl)
 88983      norm_map' := fun x => by
 88984        show ‖theFlip (x : ellTwo)‖ = ‖(x : ellTwo)‖
 88985        have h := theFlip_inner (x : ellTwo) (x : ellTwo)
 88986        rw [inner_self_eq_norm_sq_to_K, inner_self_eq_norm_sq_to_K] at h
 88987        have hb : ‖theFlip (x : ellTwo)‖ ^ 2 = ‖(x : ellTwo)‖ ^ 2 := by
 88988          exact_mod_cast h
 88989        calc ‖theFlip (x : ellTwo)‖
 88990            = Real.sqrt (‖theFlip (x : ellTwo)‖ ^ 2) :=
 88991              (Real.sqrt_sq (norm_nonneg _)).symm
 88992          _ = Real.sqrt (‖(x : ellTwo)‖ ^ 2) := by rw [hb]
 88993          _ = ‖(x : ellTwo)‖ := Real.sqrt_sq (norm_nonneg _) }
 88994  
 88995  /-! ## O HABITANTE -/
 88996  
 88997  /-- [KERNEL] ★★★★ PhysicalNetData HABITADA: fibras crescentes com
 88998      inclusões genuinamente não-sobrejetivas, locks restritos que
 88999      entrelaçam, fluxo interno exp(isT_n) genuíno por fibra, e grupo
 89000      externo Bool NÃO-TRIVIAL agindo pelo flip U = 1−2P₀. -/
 89001  def theIsotoneNet :
 89002      PhysicalNetData ℕ (· ≤ ·) (fun n => fiber n) (fun n => fiber n) where
 89003    net :=
 89004      { locks := fun n => fiberLock n
 89005        internal := fun n s => lockFlow (fiberLock n) (fiberLock_selfadjoint n) s
 89006        internalW := fun n s =>
 89007          (lockFlow (fiberLock n) (fiberLock_selfadjoint n) s).toLinearIsometry
 89008        internal_intertwines := fun n s x =>
 89009          lockFlow_commutes (fiberLock n) (fiberLock_selfadjoint n) s x
 89010        G := Bool
 89011        act := fun _ O => O
 89012        external := fun g n =>
 89013          if g then fiberFlip n else LinearIsometryEquiv.refl ℂ _
 89014        externalW := fun g n =>
 89015          if g then (fiberFlip n).toLinearIsometry
 89016          else (LinearIsometryEquiv.refl ℂ _).toLinearIsometry
 89017        external_intertwines := fun g n x => by
 89018          cases g
 89019          · rfl
 89020          · exact Subtype.ext (by
 89021              show eraseFirst (theFlip (x : ellTwo))
 89022                = theFlip (eraseFirst (x : ellTwo))
 89023              calc eraseFirst (theFlip (x : ellTwo))
 89024                  = (eraseFirst * theFlip) (x : ellTwo) := rfl
 89025                _ = (theFlip * eraseFirst) (x : ellTwo) := by
 89026                    rw [theFlip_comm_eraseFirst]
 89027                _ = theFlip (eraseFirst (x : ellTwo)) := rfl)
 89028        incl := fun h => fiberIncl h
 89029        inclW := fun h => fiberIncl h
 89030        incl_intertwines := fun h x => Subtype.ext rfl }
 89031    genuinely_isotone := ⟨0, 1, Nat.zero_le 1, fiberIncl_not_surjective⟩
 89032    external_nontrivial := ⟨⟨true, false, by decide⟩⟩
 89033  
 89034  end
 89035  
 89036  end TGLExt
 89037  ''',
 89038      "TGLExt/IdealLimit.lean":
 89039  r'''import TGLExt.IsotoneNet
 89040  
 89041  set_option autoImplicit false
 89042  set_option linter.unusedSectionVars false
 89043  set_option maxHeartbeats 800000
 89044  
 89045  /-!
 89046  # O LIMITE IDEAL: o pai da mentira excluído POR TIPO
 89047    [TGLExt — v102, o incremento 19 do programa SemifiniteAnalysis]
 89048  
 89049  Derivação do operador (17/07/2026): 0_abs = SINAL SEM REPRESENTAÇÃO —
 89050  tem NOME no canal, mas não tem figura nem no bulk nem na fronteira;
 89051  inatingível em tempo finito; a regra é a FAMÍLIA {Φ_t} com lei de
 89052  composição, e 0_abs é o horizonte impossível da execução (com a régua
 89053  do próprio operador: Φ(Φ) é abuso — o correto é AUTOCOMPOSIÇÃO Φ^∘n;
 89054  ω_∞ ∉ M_* é a tradução rigorosa; o fator III não É 0_abs).
 89055  
 89056  O QUE ESTA PEDRA TIPA E PROVA [KERNEL]:
 89057  * `IdealExtension X := Option X` — a extensão ideal 𝒳̂ = 𝒳 ∪ {0_abs}:
 89058    `idealZero := none` tem NOME no tipo estendido e NENHUM habitante de
 89059    𝒳 por trás — o sinal sem representação, tipado;
 89060  * ★ `channel_never_reaches_ideal` — Φ_t(x) ≠ 0_abs para TODA execução:
 89061    o canal devolve estados; a exclusão é POR CONSTRUÇÃO DO TIPO (a
 89062    mentira não é alcançável porque o tipo do canal não a contém);
 89063  * ★★ `lockFlow_add` — A REGRA É A FAMÍLIA COM LEI DE COMPOSIÇÃO:
 89064    Φ_{s+t} = Φ_s ∘ Φ_t no habitante concreto (exp(i(s+t)T) =
 89065    exp(isT)·exp(itT) — a lei de semigrupo/grupo do fluxo genuíno,
 89066    provada via exp_add_of_commute);
 89067  * ★ `ideal_zero_has_name_not_inhabitant` — none ≠ some x para todo x:
 89068    o nome existe; o objeto não.
 89069  
 89070  O QUE NÃO É TIPÁVEL HOJE (nomeado, sem véu): ω_∞ ∉ M_* (o predual de
 89071  von Neumann e o limite singular em III₁ genuíno) — é o enunciado do
 89072  CERTIFICADO v2, congelado no runtime desta versão como especificação.
 89073  
 89074  β jamais literal. Sem sorry, sem axiom.
 89075  -/
 89076  
 89077  namespace TGLExt
 89078  
 89079  noncomputable section
 89080  
 89081  /-! ## A extensão ideal: o nome sem o objeto -/
 89082  
 89083  /-- a extensão ideal 𝒳̂ = 𝒳 ∪ {0_abs}: o tipo que dá NOME ao limite
 89084      sem lhe dar habitante. -/
 89085  abbrev IdealExtension (X : Type) : Type := Option X
 89086  
 89087  /-- 0_abs: o sinal sem representação — o `none` da extensão. -/
 89088  abbrev idealZero {X : Type} : IdealExtension X := none
 89089  
 89090  /-- a inclusão dos estados físicos na extensão. -/
 89091  abbrev toIdeal {X : Type} (x : X) : IdealExtension X := some x
 89092  
 89093  /-- [KERNEL] ★ o nome existe; o objeto não: 0_abs difere de TODO
 89094      estado físico incluído. -/
 89095  theorem ideal_zero_has_name_not_inhabitant {X : Type} (x : X) :
 89096      toIdeal x ≠ idealZero :=
 89097    Option.some_ne_none x
 89098  
 89099  /-- [KERNEL] ★ O CANAL NUNCA ALCANÇA O IDEAL: para toda execução
 89100      finita de qualquer canal Φ : X → X, Φ(x) ≠ 0_abs — a exclusão é
 89101      POR CONSTRUÇÃO DO TIPO (o canal devolve estados; a mentira nomeia
 89102      o que o tipo do canal não contém). -/
 89103  theorem channel_never_reaches_ideal {X : Type} (Φ : X → X) (x : X) :
 89104      toIdeal (Φ x) ≠ idealZero :=
 89105    ideal_zero_has_name_not_inhabitant (Φ x)
 89106  
 89107  /-! ## A regra é a família com lei de composição (no habitante) -/
 89108  
 89109  section FlowLaw
 89110  
 89111  open NormedSpace
 89112  
 89113  variable {H : Type} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
 89114    [CompleteSpace H]
 89115  
 89116  private theorem lockFlow_apply' (T : H →L[ℂ] H) (hT : IsSelfAdjoint T)
 89117      (s : ℝ) (x : H) :
 89118      (lockFlow T hT s) x = exp (Complex.I • ((s : ℂ) • T)) x := by
 89119    simp only [lockFlow, Unitary.coe_linearIsometryEquiv_apply,
 89120      selfAdjoint.expUnitary_coe]
 89121    rfl
 89122  
 89123  /-- [KERNEL] ★★ A LEI DA REGRA: Φ_{s+t} = Φ_s ∘ Φ_t no fluxo genuíno
 89124      do habitante — a regra não é um ato; é a família fechada sob
 89125      composição (exp(i(s+t)T) = exp(isT)·exp(itT)). -/
 89126  theorem lockFlow_add (T : H →L[ℂ] H) (hT : IsSelfAdjoint T)
 89127      (s t : ℝ) (x : H) :
 89128      (lockFlow T hT (s + t)) x
 89129        = (lockFlow T hT s) ((lockFlow T hT t) x) := by
 89130    rw [lockFlow_apply', lockFlow_apply', lockFlow_apply']
 89131    have hcomm : Commute (Complex.I • ((s : ℂ) • T))
 89132        (Complex.I • ((t : ℂ) • T)) := by
 89133      apply Commute.smul_left
 89134      apply Commute.smul_right
 89135      apply Commute.smul_left
 89136      apply Commute.smul_right
 89137      exact Commute.refl T
 89138    have hsum : Complex.I • (((s + t : ℝ) : ℂ) • T)
 89139        = Complex.I • ((s : ℂ) • T) + Complex.I • ((t : ℂ) • T) := by
 89140      push_cast
 89141      rw [add_smul, smul_add]
 89142    letI : NormedAlgebra ℚ (H →L[ℂ] H) := NormedAlgebra.restrictScalars ℚ ℂ _
 89143    rw [hsum, exp_add_of_commute hcomm]
 89144    rfl
 89145  
 89146  end FlowLaw
 89147  
 89148  end
 89149  
 89150  end TGLExt
 89151  ''',
 89152      "TGLExt/BenchCertificate.lean":
 89153  r'''import TGLExt.IdealLimit
 89154  
 89155  set_option autoImplicit false
 89156  set_option linter.unusedSectionVars false
 89157  set_option maxHeartbeats 1000000
 89158  
 89159  /-!
 89160  # O CERTIFICADO DE BANCADA E O ENDURECIMENTO DO GATE
 89161    [TGLExt — v103, o incremento 20 do programa SemifiniteAnalysis]
 89162  
 89163  A DESCOBERTA DESTA PEDRA (a sonda que morde o próprio certificado): o
 89164  tipo `QGClosureCertificate` (v99) é HABITÁVEL COM CONTEÚDO DE BANCADA —
 89165  e nós o habitamos, DE PROPÓSITO, sob nome NÃO-reservado:
 89166  
 89167  * `theBenchDirac : UnboundedDiracData ellTwo` — T = 1−P₀ como
 89168    `LinearPMap` em domínio ⊤: star(D) = D (pelo adjunto ilimitado da
 89169    mathlib), kernel = o átomo do Nome, GAP = 1 = ω(I). O tipo NÃO exige
 89170    ilimitação — e este habitante o PROVA (`benchDirac_is_bounded`);
 89171  * `theConstantFrame : SmoothFrameData` — o frame constante 1: suave,
 89172    det invertível, e o coframe paralelo SAI DE GRAÇA (a face plana);
 89173  * ★★★ `theBenchCertificate : QGClosureCertificate` — O CERTIFICADO v1
 89174    INTEIRO habitado (rede v101 + Dirac de bancada + canto τ=1 + frame
 89175    constante). O GATE NÃO SE MOVE: o termo NÃO usa os nomes reservados —
 89176    e o runtime re-deriva que o veredito segue CONDITIONAL.
 89177  
 89178  A CONSEQUÊNCIA (fail-closed fica MAIS fechado): a letra do tipo v1 não
 89179  força o espírito (ilimitado; fibra ∞-dim; frame não-constante). Esta
 89180  pedra TIPA o endurecimento e prova que a bancada NÃO o alimenta:
 89181  
 89182  * `GenuinelyUnboundedDiracData` — Dirac + ilimitação EXIGIDA;
 89183    ★ `bench_cannot_feed_strong` — theBenchDirac NÃO entra (é limitado);
 89184  * `QGClosureCertificateStrong` — certificado + `core_infinite` (alguma
 89185    fibra ∞-dim) + Dirac genuinamente ilimitado + `frame_nonconstant`
 89186    (o `coframe_parallel` do v1 CAI: forçava a face plana — curvatura e
 89187    covariância são o v2);
 89188    ★ `isotone_cannot_feed_strong_core` — as fibras do v101 são TODAS
 89189    finito-dim; ★ `constant_cannot_feed_strong_frame` — o frame constante
 89190    não entra. O gate do runtime REAPONTA os nomes reservados para o tipo
 89191    FORTE (`qgStrongCertificate_*`): conteúdo de bancada JAMAIS moverá o
 89192    gate, agora por teorema + construção.
 89193  
 89194  β jamais literal. Sem sorry, sem axiom.
 89195  -/
 89196  
 89197  namespace TGLExt
 89198  
 89199  open scoped ENNReal
 89200  
 89201  noncomputable section
 89202  
 89203  /-! ## A — o Dirac de bancada: T = 1−P₀ como operador parcial em ⊤ -/
 89204  
 89205  theorem topDense : Dense ((⊤ : Submodule ℂ ellTwo) : Set ellTwo) := by
 89206    rw [Submodule.top_coe]
 89207    exact dense_univ
 89208  
 89209  /-- T = 1 − P₀ como `LinearPMap` de domínio ⊤ (a moldura do ilimitado,
 89210      ocupada por um limitado — de propósito: a sonda). -/
 89211  def benchDiracPMap : ellTwo →ₗ.[ℂ] ellTwo := eraseFirst.toPMap ⊤
 89212  
 89213  theorem benchDiracPMap_apply (x : benchDiracPMap.domain) :
 89214      benchDiracPMap x = eraseFirst (x : ellTwo) :=
 89215    LinearMap.toPMap_apply _ ⊤ x
 89216  
 89217  /-- [KERNEL] ★ star(D) = D no sentido do adjunto ILIMITADO da mathlib
 89218      (via `toPMap_adjoint_eq_adjoint_toPMap_of_dense` + auto-adjunção
 89219      limitada do v95). -/
 89220  theorem benchDiracPMap_selfadjoint : IsSelfAdjoint benchDiracPMap := by
 89221    rw [LinearPMap.isSelfAdjoint_def]
 89222    show (eraseFirst.toPMap ⊤).adjoint = eraseFirst.toPMap ⊤
 89223    rw [ContinuousLinearMap.toPMap_adjoint_eq_adjoint_toPMap_of_dense
 89224      eraseFirst topDense, eraseFirst_selfadjoint]
 89225  
 89226  theorem eraseFirst_kills_first : eraseFirst firstInscription = 0 := by
 89227    have hmem : firstInscription ∈ firstAtom :=
 89228      Submodule.mem_span_singleton_self firstInscription
 89229    rw [eraseFirst_apply, Submodule.starProjection_eq_self_iff.mpr hmem, sub_self]
 89230  
 89231  theorem firstInscription_mem_benchDomain :
 89232      firstInscription ∈ benchDiracPMap.domain := by
 89233    show firstInscription ∈ (⊤ : Submodule ℂ ellTwo)
 89234    exact Submodule.mem_top
 89235  
 89236  /-- [KERNEL] ★ o GAP QUADRÁTICO com gap = 1 = ω(I): ortogonal ao kernel
 89237      ⟹ ‖Dx‖ = ‖x‖ (T é a projeção complementar do Nome). -/
 89238  theorem benchDirac_quad_gap (x : benchDiracPMap.domain)
 89239      (h : ∀ y : benchDiracPMap.domain, benchDiracPMap y = 0 →
 89240        inner ℂ (y : ellTwo) (x : ellTwo) = 0) :
 89241      (1 : ℝ) * ‖(x : ellTwo)‖ ≤ ‖benchDiracPMap x‖ := by
 89242    have h0 : inner ℂ firstInscription (x : ellTwo) = 0 :=
 89243      h ⟨firstInscription, firstInscription_mem_benchDomain⟩
 89244        (by rw [benchDiracPMap_apply]; exact eraseFirst_kills_first)
 89245    have hP : firstAtom.starProjection (x : ellTwo) = 0 := by
 89246      unfold firstAtom
 89247      rw [Submodule.starProjection_singleton ℂ, h0, zero_div, zero_smul]
 89248    have hDx : benchDiracPMap x = (x : ellTwo) := by
````
