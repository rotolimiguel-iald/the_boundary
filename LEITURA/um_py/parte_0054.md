<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 54 de 484 · reading edition, part 54 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 67.982 a 69.361 do um.py; bytes [3838192, 3908467) da fonte (o original exato desta faixa: `curl -L -r 3838192-3908466 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0053.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0055.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0054.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 67982  abbrev ScreenVectors := Matrix (Fin 4) (Fin 2) ℝ
 67983  
 67984  def HasMatrixDerivAt {m n : Type} (A : ℝ → Matrix m n ℝ)
 67985      (dA : Matrix m n ℝ) (t : ℝ) : Prop :=
 67986    ∀ i j, HasDerivAt (fun s => A s i j) (dA i j) t
 67987  
 67988  def screenGram (g : Tensor4) (S : ScreenVectors) : ScreenMatrix := Sᵀ*g*S
 67989  def screenArea (h : ScreenMatrix) : ℝ := Real.sqrt h.det
 67990  
 67991  def detTangent2 (h dh : ScreenMatrix) : ℝ :=
 67992    dh 0 0*h 1 1+h 0 0*dh 1 1-(dh 0 1*h 1 0+h 0 1*dh 1 0)
 67993  
 67994  theorem matrix_curve_deriv_transpose {m n : Type}
 67995      (A : ℝ → Matrix m n ℝ) (dA : Matrix m n ℝ) (t : ℝ)
 67996      (hA : HasMatrixDerivAt A dA t) :
 67997      HasMatrixDerivAt (fun s => (A s)ᵀ) dAᵀ t := fun i j => hA j i
 67998  
 67999  theorem matrix_curve_deriv_mul {m n l : Type} [Fintype n]
 68000      (A : ℝ → Matrix m n ℝ) (B : ℝ → Matrix n l ℝ)
 68001      (dA : Matrix m n ℝ) (dB : Matrix n l ℝ) (t : ℝ)
 68002      (hA : HasMatrixDerivAt A dA t) (hB : HasMatrixDerivAt B dB t) :
 68003      HasMatrixDerivAt (fun s => A s*B s) (dA*B t+A t*dB) t := by
 68004    intro i j
 68005    have he : (fun s => (A s*B s) i j)=∑ k, (fun s => A s i k)*(fun s => B s k j) := by
 68006      funext s
 68007      simp [Matrix.mul_apply]
 68008    rw [he]
 68009    simpa only [Matrix.mul_apply,Matrix.add_apply,Finset.sum_add_distrib] using
 68010      HasDerivAt.sum (u := Finset.univ) (fun k _ => (hA i k).mul (hB k j))
 68011  
 68012  theorem screen_gram_derivative (g : ℝ → Tensor4) (S : ℝ → ScreenVectors)
 68013      (dg : Tensor4) (dS : ScreenVectors) (t : ℝ)
 68014      (hg : HasMatrixDerivAt g dg t) (hS : HasMatrixDerivAt S dS t) :
 68015      HasMatrixDerivAt (fun s => screenGram (g s) (S s))
 68016        ((dSᵀ*g t+(S t)ᵀ*dg)*S t+((S t)ᵀ*g t)*dS) t := by
 68017    exact matrix_curve_deriv_mul _ S _ dS t
 68018      (matrix_curve_deriv_mul _ g _ dg t (matrix_curve_deriv_transpose S dS t hS) hg) hS
 68019  
 68020  theorem determinant_curve_derivative (h : ℝ → ScreenMatrix) (dh : ScreenMatrix) (t : ℝ)
 68021      (hh : HasMatrixDerivAt h dh t) :
 68022      HasDerivAt (fun s => (h s).det) (detTangent2 (h t) dh) t := by
 68023    have he : (fun s => (h s).det)=
 68024        (fun s => h s 0 0)*(fun s => h s 1 1)-(fun s => h s 0 1)*(fun s => h s 1 0) := by
 68025      funext s
 68026      exact Matrix.det_fin_two (h s)
 68027    rw [he]
 68028    exact ((hh 0 0).mul (hh 1 1)).sub ((hh 0 1).mul (hh 1 0))
 68029  
 68030  theorem determinant_congruence_tangent (h b : ScreenMatrix) :
 68031      detTangent2 h (bᵀ*h+h*b)=2*Matrix.trace b*h.det := by
 68032    simp [detTangent2,Matrix.det_fin_two,Matrix.mul_apply,Fin.sum_univ_two,
 68033      Matrix.trace,Matrix.diag]
 68034    ring
 68035  
 68036  theorem screen_area_positive (h : ScreenMatrix) (hp : 0<h.det) : 0<screenArea h :=
 68037    Real.sqrt_pos.2 hp
 68038  
 68039  theorem screen_area_squared (h : ScreenMatrix) (hp : 0≤h.det) :
 68040      (screenArea h)^2=h.det := Real.sq_sqrt hp
 68041  
 68042  theorem screen_area_derivative (h : ℝ → ScreenMatrix) (b : ScreenMatrix) (t : ℝ)
 68043      (hp : 0<(h t).det)
 68044      (hh : HasMatrixDerivAt h (bᵀ*h t+h t*b) t) :
 68045      HasDerivAt (fun s => screenArea (h s)) (Matrix.trace b*screenArea (h t)) t := by
 68046    have hd := determinant_curve_derivative h _ t hh
 68047    rw [determinant_congruence_tangent] at hd
 68048    have ha := hd.sqrt (ne_of_gt hp)
 68049    have hr : Real.sqrt (h t).det≠0 := ne_of_gt (Real.sqrt_pos.2 hp)
 68050    have he : (2*Matrix.trace b*(h t).det)/(2*Real.sqrt (h t).det)=
 68051        Matrix.trace b*Real.sqrt (h t).det := by
 68052      apply (div_eq_iff (mul_ne_zero (by norm_num) hr)).2
 68053      calc
 68054        _=2*Matrix.trace b*(Real.sqrt (h t).det)^2 := by rw [Real.sq_sqrt hp.le]
 68055        _=_ := by ring
 68056    rw [he] at ha
 68057    exact ha
 68058  
 68059  #print axioms matrix_curve_deriv_transpose
 68060  #print axioms matrix_curve_deriv_mul
 68061  #print axioms screen_gram_derivative
 68062  #print axioms determinant_curve_derivative
 68063  #print axioms determinant_congruence_tangent
 68064  #print axioms screen_area_positive
 68065  #print axioms screen_area_squared
 68066  #print axioms screen_area_derivative
 68067  end
 68068  end ChatgptAudit
 68069  ''',
 68070      "TGLExt/ScreenEntropyObstruction.lean":
 68071  r'''-- ---------------------------------------------------------------------
 68072  -- PEDRA DA BANCADA CHATGPT — ENTREGA_012 (05-06/09/2026), transposta em 06/09/2026
 68073  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 68074  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 68075  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 68076  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 68077  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 68078  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 68079  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 68080  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 68081  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 68082  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 68083  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 68084  -- ---------------------------------------------------------------------
 68085  import TGLExt.GeometricScreenTransport
 68086  import TGLExt.BoundaryEntropyBridge
 68087  
 68088  set_option autoImplicit false
 68089  set_option maxHeartbeats 2800000
 68090  namespace ChatgptAudit
 68091  open Matrix TGLExt Filter Topology
 68092  noncomputable section
 68093  
 68094  theorem equal_past_entropy_area_derivatives (entropy area : ℝ → ℝ) (eta t ds da : ℝ)
 68095      (hs : HasDerivAt entropy ds t) (ha : HasDerivAt area da t)
 68096      (h0 : entropy t=eta*area t)
 68097      (he : ∀ᶠ s in 𝓝[<] t, entropy s=eta*area s) : ds=eta*da := by
 68098    have heq : entropy =ᶠ[𝓝[<] t] (fun s => eta*area s) := he
 68099    have hright : HasDerivWithinAt entropy (eta*da) (Set.Iio t) t :=
 68100      (ha.const_mul eta).hasDerivWithinAt.congr_of_eventuallyEq heq h0
 68101    exact (hs.hasDerivWithinAt.derivWithin (uniqueDiffWithinAt_Iio t)).symm.trans
 68102      (hright.derivWithin (uniqueDiffWithinAt_Iio t))
 68103  
 68104  theorem constant_entropy_forces_zero_area_rate (entropy eta : ℝ) (area : ℝ → ℝ)
 68105      (t da : ℝ) (heta : eta≠0) (ha : HasDerivAt area da t)
 68106      (h0 : entropy=eta*area t)
 68107      (he : ∀ᶠ s in 𝓝[<] t, entropy=eta*area s) : da=0 := by
 68108    have hd := equal_past_entropy_area_derivatives (fun _ => entropy) area eta t 0 da
 68109      (hasDerivAt_const t entropy) ha h0 he
 68110    exact (mul_eq_zero.mp hd.symm).resolve_left heta
 68111  
 68112  theorem constant_entropy_forces_zero_expansion (entropy eta theta : ℝ)
 68113      (area : ℝ → ℝ) (t : ℝ) (heta : eta≠0) (harea : area t≠0)
 68114      (ha : HasDerivAt area (theta*area t) t)
 68115      (h0 : entropy=eta*area t)
 68116      (he : ∀ᶠ s in 𝓝[<] t, entropy=eta*area s) : theta=0 := by
 68117    have hz := constant_entropy_forces_zero_area_rate entropy eta area t _ heta ha h0 he
 68118    exact (mul_eq_zero.mp hz).resolve_right harea
 68119  
 68120  theorem fixed_tower_entropy_forces_zero_expansion (P : SiteProfile) (N : ℕ)
 68121      (eta theta : ℝ) (area : ℝ → ℝ) (t : ℝ) (heta : eta≠0) (harea : area t≠0)
 68122      (ha : HasDerivAt area (theta*area t) t)
 68123      (h0 : reducedDiagonalEntropy (towerCutDensity P N)=eta*area t)
 68124      (he : ∀ᶠ s in 𝓝[<] t, reducedDiagonalEntropy (towerCutDensity P N)=eta*area s) : theta=0 :=
 68125    constant_entropy_forces_zero_expansion _ eta theta area t heta harea ha h0 he
 68126  
 68127  theorem finite_entropy_area_rate_constraint {ι : Type} [Fintype ι]
 68128      (p q : ι → ℝ) (hp : ∀ i, 0<p i) (hq : ∑ i, q i=0)
 68129      (eta theta : ℝ) (area : ℝ → ℝ)
 68130      (ha : HasDerivAt area (theta*area 0) 0)
 68131      (h0 : finiteEntropy p=eta*area 0)
 68132      (he : ∀ᶠ s in 𝓝[<] (0:ℝ), finiteEntropy (fun i => p i+s*q i)=eta*area s) :
 68133      (∑ i, q i*(-Real.log (p i)))=eta*theta*area 0 := by
 68134    have hd := equal_past_entropy_area_derivatives
 68135      (fun s => finiteEntropy (fun i => p i+s*q i)) area eta 0 _ _
 68136      (finite_entropy_first_law p q hp hq) ha (by simpa using h0) he
 68137    calc
 68138      _=eta*(theta*area 0) := hd
 68139      _=_ := by ring
 68140  
 68141  theorem geometric_expansion_excludes_frozen_tower_entropy (P : SiteProfile) (N : ℕ)
 68142      (g : ℝ → Tensor4) (S : ℝ → ScreenVectors) (D B F L : Tensor4)
 68143      (h : ScreenMatrix) (t eta : ℝ) (heta : eta≠0) (htrace : Matrix.trace B≠0)
 68144      (hFD : F*D=1) (hgram : Fᵀ*g t*F=nullScreenGram h)
 68145      (hcols : S t=screenColumns F) (hp : 0<h.det)
 68146      (hk : ∀ a, (B*F) a 0=0) (hn : (Fᵀ*g t*B*F) 0 1=0)
 68147      (hg : HasMatrixDerivAt g (Lᵀ*g t+g t*L) t)
 68148      (hS : HasMatrixDerivAt S ((B-L)*S t) t) :
 68149      ¬ (reducedDiagonalEntropy (towerCutDensity P N)=eta*screenArea (screenGram (g t) (S t)) ∧
 68150        ∀ᶠ s in 𝓝[<] t, reducedDiagonalEntropy (towerCutDensity P N)=
 68151          eta*screenArea (screenGram (g s) (S s))) := by
 68152    rintro ⟨h0,he⟩
 68153    have hv : screenGram (g t) (S t)=h := by
 68154      rw [hcols,screen_gram_in_frame,hgram,null_gram_screen_block]
 68155    have ha := geometric_screen_area_derivative g S D B F L h t hFD hgram hcols hp hk hn hg hS
 68156    have harea : screenArea (screenGram (g t) (S t))≠0 := by
 68157      rw [hv]
 68158      exact ne_of_gt (screen_area_positive h hp)
 68159    exact htrace (fixed_tower_entropy_forces_zero_expansion P N eta (Matrix.trace B)
 68160      (fun s => screenArea (screenGram (g s) (S s))) t heta harea ha h0 he)
 68161  
 68162  #print axioms equal_past_entropy_area_derivatives
 68163  #print axioms constant_entropy_forces_zero_area_rate
 68164  #print axioms constant_entropy_forces_zero_expansion
 68165  #print axioms fixed_tower_entropy_forces_zero_expansion
 68166  #print axioms finite_entropy_area_rate_constraint
 68167  #print axioms geometric_expansion_excludes_frozen_tower_entropy
 68168  end
 68169  end ChatgptAudit
 68170  ''',
 68171      "TGLExt/CovariantNullPreservation.lean":
 68172  r'''-- ---------------------------------------------------------------------
 68173  -- PEDRA DA BANCADA CHATGPT — ENTREGA_013 (05-06/09/2026), transposta em 06/09/2026
 68174  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 68175  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 68176  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 68177  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 68178  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 68179  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 68180  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 68181  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 68182  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 68183  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 68184  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 68185  -- ---------------------------------------------------------------------
 68186  import TGLExt.GeometricAreaHorizon
 68187  
 68188  set_option autoImplicit false
 68189  set_option maxHeartbeats 4000000
 68190  namespace ChatgptAudit
 68191  open Matrix Filter Topology
 68192  noncomputable section
 68193  
 68194  def tensorPair (g : Tensor4) (u v : Coordinate4) : ℝ := u ⬝ᵥ (g *ᵥ v)
 68195  
 68196  theorem tensor_pair_symmetric (g : Tensor4) (hs : gᵀ=g) (u v : Coordinate4) :
 68197      tensorPair g u v=tensorPair g v u := by
 68198    unfold tensorPair
 68199    rw [← hs,Matrix.dotProduct_transpose_mulVec]
 68200    rw [hs]
 68201  
 68202  theorem frame_pair_entry (g F : Tensor4) (i j : Fin 4) :
 68203      (Fᵀ*g*F) i j=tensorPair g (fun a => F a i) (fun a => F a j) := by
 68204    simp only [tensorPair,Matrix.mul_apply,Matrix.transpose_apply,Matrix.mulVec,dotProduct,
 68205      Fin.sum_univ_four]
 68206    ring
 68207  
 68208  theorem mixed_frame_pair_entry (g B F : Tensor4) (i j : Fin 4) :
 68209      (Fᵀ*g*B*F) i j=tensorPair g (fun a => F a i) (B.mulVec (fun a => F a j)) := by
 68210    simp only [tensorPair,Matrix.mul_apply,Matrix.transpose_apply,Matrix.mulVec,dotProduct,
 68211      Fin.sum_univ_four]
 68212    ring
 68213  
 68214  theorem quad_coordinate_derivative (g : TensorField4) (V : VectorField4) (x : Coordinate4)
 68215      (hg : ∀ a b, DifferentiableAt ℝ (fun y => g y a b) x)
 68216      (hV : ∀ a, DifferentiableAt ℝ (fun y => V y a) x) (i : Fin 4) :
 68217      coordinatePartial (fun y => tensorQuad (g y) (V y)) x i =
 68218        tensorPair (g x) (vectorPartial V x i) (V x)+
 68219        tensorPair (tensorFieldJet g x i) (V x) (V x)+
 68220        tensorPair (g x) (V x) (vectorPartial V x i) := by
 68221    have hd (a : Fin 4) : DifferentiableAt ℝ (fun y => ∑ b, g y a b*V y b) x :=
 68222      DifferentiableAt.fun_sum (fun b _ => (hg a b).mul (hV b))
 68223    change coordinatePartial (fun y => ∑ a, V y a*(∑ b, g y a b*V y b)) x i=_
 68224    rw [coordinatePartial_sum (fun a y => V y a*(∑ b, g y a b*V y b)) x (fun a => (hV a).mul (hd a)) i]
 68225    simp only [coordinatePartial_mul (fun y => V y _) (fun y => ∑ b, g y _ b*V y b) x (hV _) (hd _) i]
 68226    simp only [coordinatePartial_sum (fun b y => g y _ b*V y b) x (fun b => (hg _ b).mul (hV b)) i,
 68227      coordinatePartial_mul (fun y => g y _ _) (fun y => V y _) x (hg _ _) (hV _) i]
 68228    simp only [tensorPair,vectorPartial,tensorFieldJet,Matrix.mulVec,dotProduct,
 68229      Fin.sum_univ_four]
 68230    ring
 68231  
 68232  theorem metric_compatible_quad_derivative (U : Set Coordinate4) (g : TensorField4)
 68233      (Gamma : ConnectionField4) (V : VectorField4) (hm : MetricCompatibleOn U g Gamma)
 68234      (x : Coordinate4) (hx : x∈U) (hs : (g x)ᵀ=g x)
 68235      (hg : ∀ a b, DifferentiableAt ℝ (fun y => g y a b) x)
 68236      (hV : ∀ a, DifferentiableAt ℝ (fun y => V y a) x) (i : Fin 4) :
 68237      coordinatePartial (fun y => tensorQuad (g y) (V y)) x i=
 68238        2*tensorPair (g x) (V x) (covariantVectorDerivative Gamma V x i) := by
 68239    rw [quad_coordinate_derivative g V x hg hV i,metric_compatibility_formula U g Gamma hm x hx]
 68240    rw [tensor_pair_symmetric (g x) hs (vectorPartial V x i) (V x)]
 68241    have hs' (a b : Fin 4) : g x b a=g x a b :=
 68242      congrArg (fun A : Tensor4 => A a b) hs
 68243    simp only [tensorPair,covariantVectorDerivative,Pi.add_apply,Matrix.add_apply,
 68244      Matrix.mulVec,dotProduct,Matrix.mul_apply,Matrix.transpose_apply,Fin.sum_univ_four,
 68245      hs' 0 1,hs' 0 2,hs' 0 3,hs' 1 2,hs' 1 3,hs' 2 3]
 68246    ring
 68247  
 68248  theorem null_field_covariant_pairing (U : Set Coordinate4) (hU : IsOpen U)
 68249      (g : TensorField4) (Gamma : ConnectionField4) (V : VectorField4)
 68250      (hm : MetricCompatibleOn U g Gamma) (x : Coordinate4) (hx : x∈U)
 68251      (hs : (g x)ᵀ=g x)
 68252      (hg : ∀ a b, DifferentiableAt ℝ (fun y => g y a b) x)
 68253      (hV : ∀ a, DifferentiableAt ℝ (fun y => V y a) x)
 68254      (hn : ∀ y∈U, tensorQuad (g y) (V y)=0) (i : Fin 4) :
 68255      tensorPair (g x) (V x) (covariantVectorDerivative Gamma V x i)=0 := by
 68256    have he : (fun y => tensorQuad (g y) (V y)) =ᶠ[𝓝 x] (fun _ => (0:ℝ)) := by
 68257      filter_upwards [hU.mem_nhds hx] with y hy
 68258      exact hn y hy
 68259    have hz : coordinatePartial (fun y => tensorQuad (g y) (V y)) x i=0 := by
 68260      unfold coordinatePartial
 68261      rw [he.fderiv_eq]
 68262      simp
 68263    rw [metric_compatible_quad_derivative U g Gamma V hm x hx hs hg hV i] at hz
 68264    linarith
 68265  
 68266  theorem null_field_direction_pairing (U : Set Coordinate4) (hU : IsOpen U)
 68267      (g : TensorField4) (Gamma : ConnectionField4) (V : VectorField4)
 68268      (hm : MetricCompatibleOn U g Gamma) (x : Coordinate4) (hx : x∈U)
 68269      (hs : (g x)ᵀ=g x)
 68270      (hg : ∀ a b, DifferentiableAt ℝ (fun y => g y a b) x)
 68271      (hV : ∀ a, DifferentiableAt ℝ (fun y => V y a) x)
 68272      (hn : ∀ y∈U, tensorQuad (g y) (V y)=0) (w : Coordinate4) :
 68273      tensorPair (g x) (V x) ((covariantVectorGradient Gamma V x).mulVec w)=0 := by
 68274    have hsum : tensorPair (g x) (V x) ((covariantVectorGradient Gamma V x).mulVec w)=
 68275        ∑ i, w i*tensorPair (g x) (V x) (covariantVectorDerivative Gamma V x i) := by
 68276      simp only [tensorPair,covariantVectorGradient,Matrix.mulVec,dotProduct,Fin.sum_univ_four]
 68277      ring
 68278    rw [hsum]
 68279    simp only [null_field_covariant_pairing U hU g Gamma V hm x hx hs hg hV hn,
 68280      mul_zero,Finset.sum_const_zero]
 68281  
 68282  theorem null_field_preserves_frame_pairing (U : Set Coordinate4) (hU : IsOpen U)
 68283      (g : TensorField4) (Gamma : ConnectionField4) (V : VectorField4)
 68284      (hm : MetricCompatibleOn U g Gamma) (x : Coordinate4) (hx : x∈U)
 68285      (hs : (g x)ᵀ=g x)
 68286      (hg : ∀ a b, DifferentiableAt ℝ (fun y => g y a b) x)
 68287      (hV : ∀ a, DifferentiableAt ℝ (fun y => V y a) x)
 68288      (hn : ∀ y∈U, tensorQuad (g y) (V y)=0)
 68289      (F : Tensor4) (hF : ∀ a, F a 0=V x a) :
 68290      (Fᵀ*g x*covariantVectorGradient Gamma V x*F) 0 1=0 := by
 68291    rw [mixed_frame_pair_entry]
 68292    have he : (fun a => F a 0)=V x := funext hF
 68293    rw [he]
 68294    exact null_field_direction_pairing U hU g Gamma V hm x hx hs hg hV hn _
 68295  
 68296  #print axioms tensor_pair_symmetric
 68297  #print axioms frame_pair_entry
 68298  #print axioms mixed_frame_pair_entry
 68299  #print axioms quad_coordinate_derivative
 68300  #print axioms metric_compatible_quad_derivative
 68301  #print axioms null_field_covariant_pairing
 68302  #print axioms null_field_direction_pairing
 68303  #print axioms null_field_preserves_frame_pairing
 68304  end
 68305  end ChatgptAudit
 68306  ''',
 68307      "TGLExt/SpatialScreenConstruction.lean":
 68308  r'''-- ---------------------------------------------------------------------
 68309  -- PEDRA DA BANCADA CHATGPT — ENTREGA_013 (05-06/09/2026), transposta em 06/09/2026
 68310  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 68311  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 68312  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 68313  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 68314  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 68315  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 68316  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 68317  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 68318  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 68319  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 68320  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 68321  -- ---------------------------------------------------------------------
 68322  import TGLExt.GeometricAreaHorizon
 68323  import Mathlib.Analysis.InnerProductSpace.Projection.Reflection
 68324  
 68325  set_option autoImplicit false
 68326  set_option maxHeartbeats 3000000
 68327  namespace ChatgptAudit
 68328  open Matrix TGLExt
 68329  open scoped RealInnerProductSpace
 68330  noncomputable section
 68331  
 68332  abbrev SpatialVector := EuclideanSpace ℝ (Fin 3)
 68333  
 68334  def spatialAxis (i : Fin 3) : SpatialVector := EuclideanSpace.single i (1:ℝ)
 68335  
 68336  structure SpatialScreenBasis (u : SpatialVector) where
 68337    first : SpatialVector
 68338    second : SpatialVector
 68339    unit_first : inner ℝ first first=1
 68340    unit_second : inner ℝ second second=1
 68341    cross_zero : inner ℝ first second=0
 68342    axis_first_zero : inner ℝ u first=0
 68343    axis_second_zero : inner ℝ u second=0
 68344  
 68345  def reflectedSpatialScreen (u : SpatialVector) (hu : ‖u‖=1) : SpatialScreenBasis u := by
 68346    let R : SpatialVector ≃ₗᵢ[ℝ] SpatialVector :=
 68347      Submodule.reflection (ℝ ∙ (spatialAxis 0-u))ᗮ
 68348    have hR : R (spatialAxis 0)=u := by
 68349      apply Submodule.reflection_sub
 68350      simp [spatialAxis,hu]
 68351    refine {
 68352      first := R (spatialAxis 1)
 68353      second := R (spatialAxis 2)
 68354      unit_first := ?_
 68355      unit_second := ?_
 68356      cross_zero := ?_
 68357      axis_first_zero := ?_
 68358      axis_second_zero := ?_ }
 68359    · rw [R.inner_map_map]
 68360      simp [spatialAxis]
 68361    · rw [R.inner_map_map]
 68362      simp [spatialAxis]
 68363    · rw [R.inner_map_map]
 68364      simp [spatialAxis,EuclideanSpace.inner_single_left]
 68365    · rw [← hR,R.inner_map_map]
 68366      simp [spatialAxis,EuclideanSpace.inner_single_left]
 68367    · rw [← hR,R.inner_map_map]
 68368      simp [spatialAxis,EuclideanSpace.inner_single_left]
 68369  
 68370  theorem spatial_inner_components (u v : SpatialVector) :
 68371      inner ℝ u v=u 0*v 0+u 1*v 1+u 2*v 2 := by
 68372    simp only [PiLp.inner_apply,Fin.sum_univ_three,RCLike.inner_apply,conj_trivial]
 68373    ring
 68374  
 68375  theorem minkowski_quad_coordinates (v : Coordinate4) :
 68376      tensorQuad eta4 v=(v 0)^2-(v 1)^2-(v 2)^2-(v 3)^2 := by
 68377    have he : ![v 0,v 1,v 2,v 3]=v := by
 68378      funext i
 68379      fin_cases i <;> rfl
 68380    rw [← he]
 68381    exact tensorQuad_eta _ _ _ _
 68382  
 68383  theorem nonzero_null_time (v : Coordinate4) (hv : v≠0) (hn : tensorQuad eta4 v=0) :
 68384      v 0≠0 := by
 68385    intro ht
 68386    rw [minkowski_quad_coordinates,ht] at hn
 68387    have h1 : v 1=0 := by nlinarith [sq_nonneg (v 2),sq_nonneg (v 3)]
 68388    have h2 : v 2=0 := by nlinarith [sq_nonneg (v 1),sq_nonneg (v 3)]
 68389    have h3 : v 3=0 := by nlinarith [sq_nonneg (v 1),sq_nonneg (v 2)]
 68390    apply hv
 68391    funext i
 68392    fin_cases i
 68393    · exact ht
 68394    · exact h1
 68395    · exact h2
 68396    · exact h3
 68397  
 68398  def unitNullSpatial (v : Coordinate4) : SpatialVector :=
 68399    WithLp.toLp 2 (fun i : Fin 3 => v i.succ/v 0)
 68400  
 68401  theorem unit_null_spatial_norm (v : Coordinate4) (hv : v≠0)
 68402      (hn : tensorQuad eta4 v=0) : ‖unitNullSpatial v‖=1 := by
 68403    have ht := nonzero_null_time v hv hn
 68404    have hq := minkowski_quad_coordinates v
 68405    have hs : ‖unitNullSpatial v‖^2=1 := by
 68406      rw [EuclideanSpace.real_norm_sq_eq]
 68407      simp only [Fin.sum_univ_three]
 68408      change (v 1/v 0)^2+(v 2/v 0)^2+(v 3/v 0)^2=1
 68409      field_simp
 68410      nlinarith [hn]
 68411    nlinarith [norm_nonneg (unitNullSpatial v)]
 68412  
 68413  #print axioms reflectedSpatialScreen
 68414  #print axioms spatial_inner_components
 68415  #print axioms minkowski_quad_coordinates
 68416  #print axioms nonzero_null_time
 68417  #print axioms unit_null_spatial_norm
 68418  end
 68419  end ChatgptAudit
 68420  ''',
 68421      "TGLExt/Screen013Constructed.lean":
 68422  r'''-- ---------------------------------------------------------------------
 68423  -- PEDRA DA BANCADA CHATGPT — ENTREGA_014 (05-06/09/2026), transposta em 06/09/2026 (COPIA MECANICA de 013 sob namespace Screen013: a versao que COEXISTE com 012 no ROOT — colisao flatNullFrame; CONTADA; o original de 013 fica na bancada)
 68424  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 68425  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 68426  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 68427  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 68428  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 68429  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 68430  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 68431  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 68432  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 68433  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 68434  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 68435  -- ---------------------------------------------------------------------
 68436  import TGLExt.Screen013NullFrame
 68437  
 68438  set_option autoImplicit false
 68439  set_option maxHeartbeats 4000000
 68440  namespace ChatgptAudit.Screen013
 68441  open Matrix Filter Topology TGLExt
 68442  noncomputable section
 68443  
 68444  structure NormalizedScreenAt (g B : Tensor4) (v : Coordinate4) where
 68445    vectors : ScreenVectors
 68446    certificate : NullScreenAt g B v vectors
 68447    gram : screenGram g vectors=-1
 68448  
 68449  theorem normalized_frame_screen_gram (g : Tensor4) (v : Coordinate4)
 68450      (F : NormalizedNullFrame g v) : screenGram g (screenColumns F.frame)=-1 := by
 68451    rw [screen_gram_in_frame,F.gram,null_gram_screen_block]
 68452  
 68453  theorem negative_identity_screen_area : screenArea (-1)=1 := by
 68454    norm_num [screenArea,Matrix.det_fin_two]
 68455  
 68456  def assembleNormalizedScreen (g B : Tensor4) (v : Coordinate4)
 68457      (F : NormalizedNullFrame g v) (hn : (F.frameᵀ*g*B*F.frame) 0 1=0) :
 68458      NormalizedScreenAt g B v where
 68459    vectors := screenColumns F.frame
 68460    certificate := {
 68461      frame := F.frame
 68462      inverse := F.inverse
 68463      metric := -1
 68464      right_inverse := F.right_inverse
 68465      gram := F.gram
 68466      first_column := F.first_column
 68467      columns := rfl
 68468      first_screen_negative := by norm_num
 68469      determinant_positive := by norm_num [Matrix.det_fin_two]
 68470      preserves_null_pairing := hn }
 68471    gram := normalized_frame_screen_gram g v F
 68472  
 68473  def solderedScreenAtPoint (U : Set Coordinate4) (hU : IsOpen U)
 68474      (E D : TensorField4) (Gamma : ConnectionField4) (V : VectorField4)
 68475      (hm : MetricCompatibleOn U (frameMetricField E) Gamma)
 68476      (x : Coordinate4) (hx : x∈U)
 68477      (hED : E x*D x=1) (hDE : D x*E x=1)
 68478      (hg : ∀ a b, DifferentiableAt ℝ (fun y => frameMetricField E y a b) x)
 68479      (hV : ∀ a, DifferentiableAt ℝ (fun y => V y a) x)
 68480      (hv : V x≠0) (hn : ∀ y∈U, tensorQuad (frameMetricField E y) (V y)=0) :
 68481      NormalizedScreenAt (frameMetricField E x) (covariantVectorGradient Gamma V x) (V x) := by
 68482    let F := solderedNullFrame (E x) (D x) hED hDE (V x) hv (hn x hx)
 68483    exact assembleNormalizedScreen _ _ _ F
 68484      (null_field_preserves_frame_pairing U hU (frameMetricField E) Gamma V hm x hx
 68485        (frame_metric_symmetric E x) hg hV hn F.frame F.first_column)
 68486  
 68487  def leviCivitaScreenAtPoint (U : Set Coordinate4) (hU : IsOpen U)
 68488      (E D : TensorField4) (V : VectorField4)
 68489      (hED : ∀ y∈U, E y*D y=1) (hDE : ∀ y∈U, D y*E y=1)
 68490      (hE : SmoothMatrixOn U E) (hV : SmoothVectorOn U V)
 68491      (x : Coordinate4) (hx : x∈U) (hv : V x≠0)
 68492      (hn : ∀ y∈U, tensorQuad (frameMetricField E y) (V y)=0) :
 68493      NormalizedScreenAt (frameMetricField E x)
 68494        (covariantVectorGradient (frameLeviCivita E D) V x) (V x) := by
 68495    let g := frameMetricField E
 68496    let gi := inverseFrameMetricField D
 68497    have hgs : ∀ y∈U, (g y)ᵀ=g y := fun y _ => frame_metric_symmetric E y
 68498    have hm : MetricCompatibleOn U g (frameLeviCivita E D) :=
 68499      levi_civita_field_metric_compatible U hU g gi hgs
 68500        (fun y hy => inverse_frame_metric_left E D y (hED y hy) (hDE y hy))
 68501        (fun y hy => inverse_frame_metric_right E D y (hED y hy) (hDE y hy))
 68502    exact solderedScreenAtPoint U hU E D (frameLeviCivita E D) V hm x hx (hED x hx) (hDE x hx)
 68503      (smooth_matrix_differentiableAt U hU g (frame_metric_smooth U E hE) x hx)
 68504      (smooth_vector_differentiableAt U hU V hV x hx) hv hn
 68505  
 68506  theorem normalized_screen_at_point_area (g B : Tensor4) (v : Coordinate4)
 68507      (S : NormalizedScreenAt g B v) : screenArea (screenGram g S.vectors)=1 := by
 68508    rw [S.gram,negative_identity_screen_area]
 68509  
 68510  theorem levi_civita_null_screen_exists (U : Set Coordinate4) (hU : IsOpen U)
 68511      (E D : TensorField4) (V : VectorField4)
 68512      (hED : ∀ y∈U, E y*D y=1) (hDE : ∀ y∈U, D y*E y=1)
 68513      (hE : SmoothMatrixOn U E) (hV : SmoothVectorOn U V)
 68514      (x : Coordinate4) (hx : x∈U) (hv : V x≠0)
 68515      (hn : ∀ y∈U, tensorQuad (frameMetricField E y) (V y)=0) :
 68516      ∃ S : ScreenVectors, Nonempty (NullScreenAt (frameMetricField E x)
 68517        (covariantVectorGradient (frameLeviCivita E D) V x) (V x) S) ∧
 68518        screenGram (frameMetricField E x) S=-1 ∧ screenArea (screenGram (frameMetricField E x) S)=1 := by
 68519    let S := leviCivitaScreenAtPoint U hU E D V hED hDE hE hV x hx hv hn
 68520    exact ⟨S.vectors,⟨S.certificate⟩,S.gram,normalized_screen_at_point_area _ _ _ S⟩
 68521  
 68522  #print axioms normalized_frame_screen_gram
 68523  #print axioms negative_identity_screen_area
 68524  #print axioms assembleNormalizedScreen
 68525  #print axioms solderedScreenAtPoint
 68526  #print axioms leviCivitaScreenAtPoint
 68527  #print axioms normalized_screen_at_point_area
 68528  #print axioms levi_civita_null_screen_exists
 68529  end
 68530  end ChatgptAudit.Screen013
 68531  ''',
 68532      "TGLExt/Screen013Controls.lean":
 68533  r'''-- ---------------------------------------------------------------------
 68534  -- PEDRA DA BANCADA CHATGPT — ENTREGA_014 (05-06/09/2026), transposta em 06/09/2026 (COPIA MECANICA de 013 sob namespace Screen013: a versao que COEXISTE com 012 no ROOT — colisao flatNullFrame; CONTADA; o original de 013 fica na bancada)
 68535  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 68536  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 68537  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 68538  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 68539  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 68540  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 68541  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 68542  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 68543  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 68544  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 68545  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 68546  -- ---------------------------------------------------------------------
 68547  import TGLExt.Screen013Constructed
 68548  
 68549  set_option autoImplicit false
 68550  set_option maxHeartbeats 3000000
 68551  namespace ChatgptAudit.Screen013
 68552  open Matrix TGLExt
 68553  noncomputable section
 68554  
 68555  theorem zero_direction_has_no_null_screen (g B : Tensor4) (S : ScreenVectors) :
 68556      ¬ Nonempty (NullScreenAt g B 0 S) := by
 68557    rintro ⟨F⟩
 68558    have hDF : F.inverse*F.frame=1 := mul_eq_one_comm.mp F.right_inverse
 68559    have he := congrArg (fun A : Tensor4 => A 0 0) hDF
 68560    simp only [Matrix.mul_apply,F.first_column,Pi.zero_apply,mul_zero,Finset.sum_const_zero,
 68561      Matrix.one_apply,ite_true] at he
 68562    norm_num at he
 68563  
 68564  def offAxisNullVector : Coordinate4 := ![5,3,4,0]
 68565  
 68566  theorem off_axis_vector_nonzero : offAxisNullVector≠0 := by
 68567    intro h
 68568    have he := congrArg (fun v : Coordinate4 => v 0) h
 68569    norm_num [offAxisNullVector] at he
 68570  
 68571  theorem off_axis_vector_null : tensorQuad eta4 offAxisNullVector=0 := by
 68572    rw [minkowski_quad_coordinates]
 68573    norm_num [offAxisNullVector,Matrix.cons_val_two,Matrix.cons_val_three]
 68574  
 68575  def offAxisNullFrame : NormalizedNullFrame eta4 offAxisNullVector :=
 68576    flatNullFrame offAxisNullVector off_axis_vector_nonzero off_axis_vector_null
 68577  
 68578  theorem off_axis_frame_verified :
 68579      offAxisNullFrame.frame*offAxisNullFrame.inverse=1 ∧
 68580      offAxisNullFrame.frameᵀ*eta4*offAxisNullFrame.frame=nullScreenGram (-1) ∧
 68581      (∀ a, offAxisNullFrame.frame a 0=offAxisNullVector a) :=
 68582    ⟨offAxisNullFrame.right_inverse,offAxisNullFrame.gram,offAxisNullFrame.first_column⟩
 68583  
 68584  theorem normalized_family_area_constant (g : ℝ → Tensor4) (S : ℝ → ScreenVectors)
 68585      (hn : ∀ t, screenGram (g t) (S t)=-1) :
 68586      (fun t => screenArea (screenGram (g t) (S t)))=(fun _ => (1:ℝ)) := by
 68587    funext t
 68588    rw [hn t,negative_identity_screen_area]
 68589  
 68590  theorem normalized_family_expansion_obstruction (g : ℝ → Tensor4)
 68591      (S : ℝ → ScreenVectors) (theta t : ℝ)
 68592      (hn : ∀ s, screenGram (g s) (S s)=-1)
 68593      (hr : HasDerivAt (fun s => screenArea (screenGram (g s) (S s)))
 68594        (theta*screenArea (screenGram (g t) (S t))) t) : theta=0 := by
 68595    rw [hn t,negative_identity_screen_area,mul_one] at hr
 68596    rw [normalized_family_area_constant g S hn] at hr
 68597    exact hr.unique (hasDerivAt_const t (1:ℝ))
 68598  
 68599  #print axioms zero_direction_has_no_null_screen
 68600  #print axioms off_axis_vector_nonzero
 68601  #print axioms off_axis_vector_null
 68602  #print axioms offAxisNullFrame
 68603  #print axioms off_axis_frame_verified
 68604  #print axioms normalized_family_area_constant
 68605  #print axioms normalized_family_expansion_obstruction
 68606  end
 68607  end ChatgptAudit.Screen013
 68608  ''',
 68609      "TGLExt/Screen013NullFrame.lean":
 68610  r'''-- ---------------------------------------------------------------------
 68611  -- PEDRA DA BANCADA CHATGPT — ENTREGA_014 (05-06/09/2026), transposta em 06/09/2026 (COPIA MECANICA de 013 sob namespace Screen013: a versao que COEXISTE com 012 no ROOT — colisao flatNullFrame; CONTADA; o original de 013 fica na bancada)
 68612  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 68613  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 68614  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 68615  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 68616  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 68617  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 68618  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 68619  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 68620  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 68621  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 68622  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 68623  -- ---------------------------------------------------------------------
 68624  import TGLExt.CovariantNullPreservation
 68625  import TGLExt.SpatialScreenConstruction
 68626  
 68627  set_option autoImplicit false
 68628  set_option maxHeartbeats 4000000
 68629  namespace ChatgptAudit.Screen013
 68630  open Matrix TGLExt
 68631  noncomputable section
 68632  
 68633  def spacetimeLift (t : ℝ) (u : SpatialVector) : Coordinate4 := ![t,u 0,u 1,u 2]
 68634  
 68635  theorem minkowski_pair_lift (t s : ℝ) (u w : SpatialVector) :
 68636      tensorPair eta4 (spacetimeLift t u) (spacetimeLift s w)=t*s-inner ℝ u w := by
 68637    rw [spatial_inner_components]
 68638    simp [tensorPair,spacetimeLift,eta4,Matrix.mulVec,dotProduct,Fin.sum_univ_four]
 68639    ring
 68640  
 68641  def nullFrameMatrix (t : ℝ) (u : SpatialVector) (S : SpatialScreenBasis u) : Tensor4 :=
 68642    fun a => ![(spacetimeLift t (t • u)) a,
 68643      (spacetimeLift (-(2*t)⁻¹) ((2*t)⁻¹ • u)) a,
 68644      (spacetimeLift 0 S.first) a,(spacetimeLift 0 S.second) a]
 68645  
 68646  theorem null_frame_matrix_gram (t : ℝ) (ht : t≠0) (u : SpatialVector)
 68647      (hu : inner ℝ u u=1) (S : SpatialScreenBasis u) :
 68648      (nullFrameMatrix t u S)ᵀ*eta4*nullFrameMatrix t u S=nullScreenGram (-1) := by
 68649    have hfu : inner ℝ S.first u=0 := by rw [real_inner_comm,S.axis_first_zero]
 68650    have hsu : inner ℝ S.second u=0 := by rw [real_inner_comm,S.axis_second_zero]
 68651    have hsf : inner ℝ S.second S.first=0 := by rw [real_inner_comm,S.cross_zero]
 68652    ext i j
 68653    rw [frame_pair_entry]
 68654    fin_cases i <;> fin_cases j
 68655    all_goals first
 68656      | change tensorPair eta4 (spacetimeLift t (t • u)) (spacetimeLift t (t • u))=_
 68657      | change tensorPair eta4 (spacetimeLift t (t • u)) (spacetimeLift (-(2*t)⁻¹) ((2*t)⁻¹ • u))=_
 68658      | change tensorPair eta4 (spacetimeLift t (t • u)) (spacetimeLift 0 S.first)=_
 68659      | change tensorPair eta4 (spacetimeLift t (t • u)) (spacetimeLift 0 S.second)=_
 68660      | change tensorPair eta4 (spacetimeLift (-(2*t)⁻¹) ((2*t)⁻¹ • u)) (spacetimeLift t (t • u))=_
 68661      | change tensorPair eta4 (spacetimeLift (-(2*t)⁻¹) ((2*t)⁻¹ • u)) (spacetimeLift (-(2*t)⁻¹) ((2*t)⁻¹ • u))=_
 68662      | change tensorPair eta4 (spacetimeLift (-(2*t)⁻¹) ((2*t)⁻¹ • u)) (spacetimeLift 0 S.first)=_
 68663      | change tensorPair eta4 (spacetimeLift (-(2*t)⁻¹) ((2*t)⁻¹ • u)) (spacetimeLift 0 S.second)=_
 68664      | change tensorPair eta4 (spacetimeLift 0 S.first) (spacetimeLift t (t • u))=_
 68665      | change tensorPair eta4 (spacetimeLift 0 S.first) (spacetimeLift (-(2*t)⁻¹) ((2*t)⁻¹ • u))=_
 68666      | change tensorPair eta4 (spacetimeLift 0 S.first) (spacetimeLift 0 S.first)=_
 68667      | change tensorPair eta4 (spacetimeLift 0 S.first) (spacetimeLift 0 S.second)=_
 68668      | change tensorPair eta4 (spacetimeLift 0 S.second) (spacetimeLift t (t • u))=_
 68669      | change tensorPair eta4 (spacetimeLift 0 S.second) (spacetimeLift (-(2*t)⁻¹) ((2*t)⁻¹ • u))=_
 68670      | change tensorPair eta4 (spacetimeLift 0 S.second) (spacetimeLift 0 S.first)=_
 68671      | change tensorPair eta4 (spacetimeLift 0 S.second) (spacetimeLift 0 S.second)=_
 68672    all_goals rw [minkowski_pair_lift]
 68673    all_goals simp only [real_inner_smul_left,real_inner_smul_right,hu,S.unit_first,
 68674      S.unit_second,S.cross_zero,S.axis_first_zero,S.axis_second_zero,hfu,hsu,hsf]
 68675    all_goals norm_num [nullScreenGram,Matrix.cons_val_two,Matrix.cons_val_three]
 68676    all_goals try field_simp
 68677    all_goals ring
 68678  
 68679  theorem normalized_null_gram_squared :
 68680      nullScreenGram (-1)*nullScreenGram (-1)=(1:Tensor4) := by
 68681    ext i j
 68682    fin_cases i <;> fin_cases j <;>
 68683      norm_num [nullScreenGram,Matrix.mul_apply,Fin.sum_univ_four,Matrix.cons_val_two,Matrix.cons_val_three]
 68684  
 68685  structure NormalizedNullFrame (g : Tensor4) (v : Coordinate4) where
 68686    frame : Tensor4
 68687    inverse : Tensor4
 68688    right_inverse : frame*inverse=1
 68689    gram : frameᵀ*g*frame=nullScreenGram (-1)
 68690    first_column : ∀ a, frame a 0=v a
 68691  
 68692  def flatNullFrame (v : Coordinate4) (hv : v≠0) (hn : tensorQuad eta4 v=0) :
 68693      NormalizedNullFrame eta4 v := by
 68694    let u := unitNullSpatial v
 68695    have hu : ‖u‖=1 := unit_null_spatial_norm v hv hn
 68696    let S := reflectedSpatialScreen u hu
 68697    let F := nullFrameMatrix (v 0) u S
 68698    let D := nullScreenGram (-1)*Fᵀ*eta4
 68699    have ht := nonzero_null_time v hv hn
 68700    have huu : inner ℝ u u=1 := by rw [real_inner_self_eq_norm_sq,hu]; norm_num
 68701    have hgram : Fᵀ*eta4*F=nullScreenGram (-1) := null_frame_matrix_gram _ ht u huu S
 68702    have hDF : D*F=1 := by
 68703      change (nullScreenGram (-1)*Fᵀ*eta4)*F=1
 68704      calc
 68705        _=nullScreenGram (-1)*(Fᵀ*eta4*F) := by simp only [Matrix.mul_assoc]
 68706        _=1 := by rw [hgram]; exact normalized_null_gram_squared
 68707    refine {
 68708      frame := F
 68709      inverse := D
 68710      right_inverse := mul_eq_one_comm.mp hDF
 68711      gram := hgram
 68712      first_column := ?_ }
 68713    intro a
 68714    fin_cases a
 68715    · rfl
 68716    · change v 0*(v 1/v 0)=v 1
 68717      field_simp
 68718    · change v 0*(v 2/v 0)=v 2
 68719      field_simp
 68720    · change v 0*(v 3/v 0)=v 3
 68721      field_simp
 68722  
 68723  theorem invertible_solder_nonzero (E D : Tensor4) (hDE : D*E=1)
 68724      (v : Coordinate4) (hv : v≠0) : E.mulVec v≠0 := by
 68725    intro h
 68726    apply hv
 68727    have he := congrArg (fun w : Coordinate4 => D.mulVec w) h
 68728    rw [Matrix.mulVec_mulVec,hDE,Matrix.one_mulVec,Matrix.mulVec_zero] at he
 68729    exact he
 68730  
 68731  def solderedNullFrame (E D : Tensor4) (hED : E*D=1) (hDE : D*E=1)
 68732      (v : Coordinate4) (hv : v≠0) (hn : tensorQuad (Eᵀ*eta4*E) v=0) :
 68733      NormalizedNullFrame (Eᵀ*eta4*E) v := by
 68734    have hn' : tensorQuad eta4 (E.mulVec v)=0 := by
 68735      rw [← tensorQuad_congruence]
 68736      exact hn
 68737    let F := flatNullFrame (E.mulVec v) (invertible_solder_nonzero E D hDE v hv) hn'
 68738    refine {
 68739      frame := D*F.frame
 68740      inverse := F.inverse*E
 68741      right_inverse := ?_
 68742      gram := ?_
 68743      first_column := ?_ }
 68744    · calc
 68745        (D*F.frame)*(F.inverse*E)=D*(F.frame*F.inverse)*E := by simp only [Matrix.mul_assoc]
 68746        _=1 := by rw [F.right_inverse,Matrix.mul_one,hDE]
 68747    · calc
 68748        (D*F.frame)ᵀ*(Eᵀ*eta4*E)*(D*F.frame)=
 68749          F.frameᵀ*(E*D)ᵀ*eta4*(E*D)*F.frame := by
 68750            simp only [Matrix.transpose_mul,Matrix.mul_assoc]
 68751        _=nullScreenGram (-1) := by simp only [hED,Matrix.transpose_one,Matrix.mul_one,F.gram]
 68752    · intro a
 68753      change ∑ j, D a j*F.frame j 0=v a
 68754      simp only [F.first_column]
 68755      have he : D.mulVec (E.mulVec v)=v := by
 68756        rw [Matrix.mulVec_mulVec,hDE,Matrix.one_mulVec]
 68757      exact congrArg (fun w : Coordinate4 => w a) he
 68758  
 68759  #print axioms minkowski_pair_lift
 68760  #print axioms null_frame_matrix_gram
 68761  #print axioms normalized_null_gram_squared
 68762  #print axioms flatNullFrame
 68763  #print axioms invertible_solder_nonzero
 68764  #print axioms solderedNullFrame
 68765  end
 68766  end ChatgptAudit.Screen013
 68767  ''',
 68768      "TGLExt/ScreenFrameCompletion.lean":
 68769  r'''-- ---------------------------------------------------------------------
 68770  -- PEDRA DA BANCADA CHATGPT — ENTREGA_014 (05-06/09/2026), transposta em 06/09/2026
 68771  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 68772  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 68773  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 68774  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 68775  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 68776  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 68777  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 68778  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 68779  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 68780  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 68781  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 68782  -- ---------------------------------------------------------------------
 68783  import TGLExt.Screen013Constructed
 68784  
 68785  set_option autoImplicit false
 68786  set_option maxHeartbeats 7000000
 68787  set_option maxRecDepth 4096
 68788  namespace ChatgptAudit.Screen014
 68789  open Matrix
 68790  noncomputable section
 68791  
 68792  def rawScreenGram (a b c : ℝ) (h : ScreenMatrix) : Tensor4 :=
 68793    !![0,-1,0,0; -1,a,b,c; 0,b,h 0 0,h 0 1; 0,c,h 1 0,h 1 1]
 68794  
 68795  def completionQ0 (b c : ℝ) (h : ScreenMatrix) : ℝ := (h 1 1*b-h 0 1*c)/h.det
 68796  def completionQ1 (b c : ℝ) (h : ScreenMatrix) : ℝ := (h 0 0*c-h 1 0*b)/h.det
 68797  def nullCompletion (a b c : ℝ) (h : ScreenMatrix) : Tensor4 :=
 68798    !![1,(a-b*completionQ0 b c h-c*completionQ1 b c h)/2,0,0;
 68799       0,1,0,0; 0,-completionQ0 b c h,1,0; 0,-completionQ1 b c h,0,1]
 68800  
 68801  theorem raw_gram_shape (G : Tensor4) (hs : Gᵀ=G)
 68802      (h00 : G 0 0=0) (h01 : G 0 1= -1) (h02 : G 0 2=0) (h03 : G 0 3=0) :
 68803      G=rawScreenGram (G 1 1) (G 1 2) (G 1 3) (screenBlock G) := by
 68804    have hs' (i j : Fin 4) : G j i=G i j := congrArg (fun M : Tensor4 => M i j) hs
 68805    ext i j
 68806    fin_cases i <;> fin_cases j <;>
 68807      simp [rawScreenGram,screenBlock,screenIndex,Matrix.cons_val_two,Matrix.cons_val_three,
 68808        hs' 0 1,hs' 0 2,hs' 0 3,hs' 1 2,hs' 1 3,h00,h01,h02,h03]
 68809  
 68810  def coefficientCompletion (a b c p q : ℝ) : Tensor4 :=
 68811    !![1,(a-b*p-c*q)/2,0,0; 0,1,0,0; 0,-p,1,0; 0,-q,0,1]
 68812  
 68813  theorem completion_coefficients_solve (b c : ℝ) (h : ScreenMatrix) (hd : h.det≠0) :
 68814      h 0 0*completionQ0 b c h+h 0 1*completionQ1 b c h=b ∧
 68815      h 1 0*completionQ0 b c h+h 1 1*completionQ1 b c h=c := by
 68816    constructor
 68817    · calc
 68818        _=(h.det*b)/h.det := by
 68819          simp only [completionQ0,completionQ1,Matrix.det_fin_two]
 68820          ring
 68821        _=b := by field_simp
 68822    · calc
 68823        _=(h.det*c)/h.det := by
 68824          simp only [completionQ0,completionQ1,Matrix.det_fin_two]
 68825          ring
 68826        _=c := by field_simp
 68827  
 68828  theorem completed_gram_coefficients (a b c p q : ℝ) (h : ScreenMatrix)
 68829      (hs : hᵀ=h) (hp : h 0 0*p+h 0 1*q=b) (hq : h 1 0*p+h 1 1*q=c) :
 68830      (coefficientCompletion a b c p q)ᵀ*rawScreenGram a b c h*
 68831        coefficientCompletion a b c p q=nullScreenGram h := by
 68832    have h10 : h 1 0=h 0 1 := congrArg (fun M : ScreenMatrix => M 0 1) hs
 68833    rw [← hp,← hq]
 68834    ext i j
 68835    rw [frame_pair_entry]
 68836    fin_cases i <;> fin_cases j <;>
 68837      simp [tensorPair,Matrix.mulVec,dotProduct,coefficientCompletion,rawScreenGram,
 68838        nullScreenGram,Fin.sum_univ_four,h10,Matrix.cons_val_two,Matrix.cons_val_three] <;> ring
 68839  
 68840  theorem completed_gram (a b c : ℝ) (h : ScreenMatrix) (hs : hᵀ=h) (hd : h.det≠0) :
 68841      (nullCompletion a b c h)ᵀ*rawScreenGram a b c h*nullCompletion a b c h=nullScreenGram h := by
 68842    have hc := completion_coefficients_solve b c h hd
 68843    exact completed_gram_coefficients a b c (completionQ0 b c h) (completionQ1 b c h) h hs hc.1 hc.2
 68844  
 68845  theorem completion_first_column (F : Tensor4) (a b c : ℝ) (h : ScreenMatrix) :
 68846      ∀ i, (F*nullCompletion a b c h) i 0=F i 0 := by
 68847    intro i
 68848    simp [nullCompletion,Matrix.mul_apply,Fin.sum_univ_four,
 68849      Matrix.cons_val_two,Matrix.cons_val_three]
 68850  
 68851  theorem completion_keeps_screen (F : Tensor4) (a b c : ℝ) (h : ScreenMatrix) :
 68852      screenColumns (F*nullCompletion a b c h)=screenColumns F := by
 68853    ext i j
 68854    fin_cases j <;>
 68855      simp [screenColumns,screenIndex,nullCompletion,Matrix.mul_apply,Fin.sum_univ_four,
 68856        Matrix.cons_val_two,Matrix.cons_val_three]
 68857  
 68858  theorem null_screen_gram_determinant (h : ScreenMatrix) :
 68859      (nullScreenGram h).det= -h.det := by
 68860    have hminor : (nullScreenGram h).submatrix Fin.succ (1:Fin 4).succAbove=
 68861        !![-1,0,0;0,h 0 0,h 0 1;0,h 1 0,h 1 1] := by
 68862      ext i j
 68863      fin_cases i <;> fin_cases j <;> rfl
 68864    rw [Matrix.det_succ_row_zero]
 68865    simp only [Fin.sum_univ_four]
 68866    rw [hminor]
 68867    norm_num [nullScreenGram,Matrix.cons_val_two,Matrix.cons_val_three,
 68868      Matrix.det_fin_three,Matrix.det_fin_two]
 68869    ring
 68870  
 68871  theorem frame_det_nonzero_from_null_gram (g F : Tensor4) (h : ScreenMatrix)
 68872      (hgram : Fᵀ*g*F=nullScreenGram h) (hd : h.det≠0) : F.det≠0 := by
 68873    intro hz
 68874    have he := congrArg Matrix.det hgram
 68875    rw [Matrix.det_mul,Matrix.det_mul,Matrix.det_transpose,hz,
 68876      null_screen_gram_determinant] at he
 68877    apply hd
 68878    linarith
 68879  
 68880  def completedNullScreen (g B : Tensor4) (v : Coordinate4) (F : Tensor4)
 68881      (a b c : ℝ) (h : ScreenMatrix)
 68882      (hs : hᵀ=h) (hgram : Fᵀ*g*F=rawScreenGram a b c h)
 68883      (hf : ∀ i, F i 0=v i) (hnegative : h 0 0 < 0) (hd : 0 < h.det)
 68884      (hpair : ∀ w, tensorPair g v (B.mulVec w)=0) :
 68885      NullScreenAt g B v (screenColumns F) := by
 68886    let C := nullCompletion a b c h
 68887    let Fc := F*C
 68888    have hg : Fcᵀ*g*Fc=nullScreenGram h := by
 68889      calc
 68890        Fcᵀ*g*Fc=Cᵀ*(Fᵀ*g*F)*C := by
 68891          simp only [Fc,Matrix.transpose_mul,Matrix.mul_assoc]
 68892        _=nullScreenGram h := by rw [hgram]; exact completed_gram a b c h hs (ne_of_gt hd)
 68893    have hcol : ∀ i, Fc i 0=v i := by
 68894      intro i
 68895      change (F*nullCompletion a b c h) i 0=v i
 68896      rw [completion_first_column,hf]
 68897    refine {
 68898      frame := Fc
 68899      inverse := Fc⁻¹
 68900      metric := h
 68901      right_inverse := Matrix.mul_nonsing_inv _ (isUnit_iff_ne_zero.2
 68902        (frame_det_nonzero_from_null_gram g Fc h hg (ne_of_gt hd)))
 68903      gram := hg
 68904      first_column := hcol
 68905      columns := (completion_keeps_screen F a b c h).symm
 68906      first_screen_negative := hnegative
 68907      determinant_positive := hd
 68908      preserves_null_pairing := ?_ }
 68909    rw [mixed_frame_pair_entry]
 68910    have he : (fun i => Fc i 0)=v := funext hcol
 68911    rw [he]
 68912    exact hpair _
 68913  
 68914  #print axioms raw_gram_shape
 68915  #print axioms completion_coefficients_solve
 68916  #print axioms completed_gram_coefficients
 68917  #print axioms completed_gram
 68918  #print axioms completion_first_column
 68919  #print axioms completion_keeps_screen
 68920  #print axioms null_screen_gram_determinant
 68921  #print axioms frame_det_nonzero_from_null_gram
 68922  #print axioms completedNullScreen
 68923  end
 68924  end ChatgptAudit.Screen014
 68925  ''',
 68926      "TGLExt/ScreenImportIntegration.lean":
 68927  r'''-- ---------------------------------------------------------------------
 68928  -- PEDRA DA BANCADA CHATGPT — ENTREGA_014 (05-06/09/2026), transposta em 06/09/2026
 68929  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 68930  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 68931  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 68932  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 68933  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 68934  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 68935  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 68936  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 68937  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 68938  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 68939  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 68940  -- ---------------------------------------------------------------------
 68941  import TGLExt.GeometricScreenControls
 68942  import TGLExt.Screen013Controls
 68943  
 68944  set_option autoImplicit false
 68945  namespace ChatgptAudit.Screen014
 68946  open Matrix TGLExt
 68947  noncomputable section
 68948  
 68949  theorem previous_and_constructed_frames_coexist :
 68950      ChatgptAudit.flatNullFrame*flatNullInverse=1 ∧
 68951      Screen013.offAxisNullFrame.frame*Screen013.offAxisNullFrame.inverse=1 ∧
 68952      Screen013.offAxisNullFrame.frameᵀ*eta4*Screen013.offAxisNullFrame.frame=nullScreenGram (-1) :=
 68953    ⟨flat_null_inverse,Screen013.offAxisNullFrame.right_inverse,Screen013.offAxisNullFrame.gram⟩
 68954  
 68955  #print axioms previous_and_constructed_frames_coexist
 68956  end
 68957  end ChatgptAudit.Screen014
 68958  ''',
 68959      "TGLExt/ScreenPairTransport.lean":
 68960  r'''-- ---------------------------------------------------------------------
 68961  -- PEDRA DA BANCADA CHATGPT — ENTREGA_014 (05-06/09/2026), transposta em 06/09/2026
 68962  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 68963  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 68964  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 68965  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 68966  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 68967  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 68968  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 68969  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 68970  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 68971  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 68972  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 68973  -- ---------------------------------------------------------------------
 68974  import TGLExt.ScreenTransportODE
 68975  
 68976  set_option autoImplicit false
 68977  set_option maxHeartbeats 5000000
 68978  namespace ChatgptAudit.Screen014
 68979  open Matrix Filter Topology Set
 68980  open scoped Matrix.Norms.Elementwise
 68981  noncomputable section
 68982  
 68983  def vectorColumn (v : Coordinate4) : Matrix (Fin 4) (Fin 1) ℝ := fun a _ => v a
 68984  
 68985  theorem vector_column_pair (g : Tensor4) (u v : Coordinate4) :
 68986      ((vectorColumn u)ᵀ*g*vectorColumn v) 0 0=tensorPair g u v := by
 68987    simp only [vectorColumn,tensorPair,Matrix.mul_apply,Matrix.transpose_apply,Matrix.mulVec,
 68988      dotProduct,Fin.sum_univ_four]
 68989    ring
 68990  
 68991  theorem pair_curve_derivative (g : ℝ → Tensor4) (u v : ℝ → Coordinate4)
 68992      (dg : Tensor4) (du dv : Coordinate4) (t : ℝ)
 68993      (hg : HasMatrixDerivAt g dg t) (hu : HasDerivAt u du t) (hv : HasDerivAt v dv t) :
 68994      HasDerivAt (fun s => tensorPair (g s) (u s) (v s))
 68995        (tensorPair (g t) du (v t)+tensorPair dg (u t) (v t)+tensorPair (g t) (u t) dv) t := by
 68996    have hcu : HasMatrixDerivAt (fun s => vectorColumn (u s)) (vectorColumn du) t :=
 68997      fun a _ => hasDerivAt_pi.mp hu a
 68998    have hcv : HasMatrixDerivAt (fun s => vectorColumn (v s)) (vectorColumn dv) t :=
 68999      fun a _ => hasDerivAt_pi.mp hv a
 69000    have hd := matrix_curve_deriv_mul _ (fun s => vectorColumn (v s)) _ (vectorColumn dv) t
 69001      (matrix_curve_deriv_mul _ g _ dg t (matrix_curve_deriv_transpose _ _ t hcu) hg) hcv 0 0
 69002    have he : (fun s => ((vectorColumn (u s))ᵀ*g s*vectorColumn (v s)) 0 0)=
 69003        (fun s => tensorPair (g s) (u s) (v s)) := by
 69004      funext s
 69005      exact vector_column_pair _ _ _
 69006    rw [he] at hd
 69007    simpa only [Matrix.add_mul,Matrix.add_apply,vector_column_pair] using hd
 69008  
 69009  theorem generator_pair_cancellation (g L B : Tensor4) (u v : Coordinate4) :
 69010      tensorPair g ((B-L).mulVec u) v+tensorPair (Lᵀ*g+g*L) u v+
 69011        tensorPair g u ((B-L).mulVec v)=tensorPair g (B.mulVec u) v+tensorPair g u (B.mulVec v) := by
 69012    simp only [tensorPair,Matrix.mulVec,dotProduct,Matrix.mul_apply,Matrix.transpose_apply,
 69013      Matrix.add_apply,Matrix.sub_apply,Fin.sum_univ_four]
 69014    ring
 69015  
 69016  theorem frame_column_transport (A F : Tensor4) (curve : ℝ → Tensor4) (t : ℝ)
 69017      (hF : HasMatrixDerivAt curve (A*F) t) (j : Fin 4) :
 69018      HasDerivAt (fun s a => curve s a j) (A.mulVec (fun a => F a j)) t := by
 69019    apply hasDerivAt_pi.2
 69020    intro a
 69021    exact hF a j
 69022  
 69023  theorem transported_null_pair_derivative (U : Set Coordinate4) (hU : IsOpen U)
 69024      (g : TensorField4) (Gamma : ConnectionField4) (V : VectorField4)
 69025      (hm : MetricCompatibleOn U g Gamma) (hgs : ∀ x∈U, (g x)ᵀ=g x)
 69026      (hg : SmoothMatrixOn U g) (hV : SmoothVectorOn U V)
 69027      (hn : ∀ x∈U, tensorQuad (g x) (V x)=0)
 69028      (hgeo : Set.EqOn (vectorAcceleration Gamma V) (fun _ => 0) U)
 69029      (curve : ℝ → Coordinate4) (Z : ℝ → Coordinate4) (t : ℝ)
 69030      (ht : curve t∈U) (hc : HasDerivAt curve (V (curve t)) t)
 69031      (hZ : HasDerivAt Z ((transportGenerator Gamma V (curve t)).mulVec (Z t)) t) :
 69032      HasDerivAt (fun s => tensorPair (g (curve s)) (V (curve s)) (Z s)) 0 t := by
 69033    let x := curve t
 69034    let B := covariantVectorGradient Gamma V x
 69035    let L := connectionAlong Gamma x (V x)
 69036    have hdg := metric_along_curve_derivative U g Gamma hm x (V x) ht
 69037      (smooth_matrix_differentiableAt U hU g hg x ht) curve t hc rfl
 69038    have hdV := velocity_along_flow_derivative Gamma V curve t
 69039      (smooth_vector_differentiableAt U hU V hV x ht) hc
 69040    have hd := pair_curve_derivative (fun s => g (curve s)) (fun s => V (curve s)) Z
 69041      (Lᵀ*g x+g x*L) ((B-L).mulVec (V x)) ((B-L).mulVec (Z t)) t hdg hdV hZ
 69042    have ha : B.mulVec (V x)=0 := hgeo ht
 69043    have hz : tensorPair (g x) (V x) (B.mulVec (Z t))=0 :=
 69044      null_field_direction_pairing U hU g Gamma V hm x ht (hgs x ht)
 69045        (smooth_matrix_differentiableAt U hU g hg x ht)
 69046        (smooth_vector_differentiableAt U hU V hV x ht) hn (Z t)
 69047    have hv : tensorPair (g x) ((B-L).mulVec (V x)) (Z t)+
 69048        tensorPair (Lᵀ*g x+g x*L) (V x) (Z t)+tensorPair (g x) (V x) ((B-L).mulVec (Z t))=0 := by
 69049      rw [generator_pair_cancellation,ha,hz]
 69050      simp [tensorPair]
 69051    rw [hv] at hd
 69052    exact hd
 69053  
 69054  theorem frame_flow_pair_preserved (U : Set Coordinate4) (hU : IsOpen U)
 69055      (g : TensorField4) (Gamma : ConnectionField4) (V : VectorField4)
 69056      (hm : MetricCompatibleOn U g Gamma) (hgs : ∀ y∈U, (g y)ᵀ=g y)
 69057      (hg : SmoothMatrixOn U g) (hV : SmoothVectorOn U V)
 69058      (hn : ∀ y∈U, tensorQuad (g y) (V y)=0)
 69059      (hgeo : Set.EqOn (vectorAcceleration Gamma V) (fun _ => 0) U)
 69060      (x : Coordinate4) (F : Tensor4)
 69061      (P : LocalFrameFlow U V (transportGenerator Gamma V) x F)
 69062      (j : Fin 4) (t : ℝ) (ht : t∈Ioo (-P.radius) P.radius) :
 69063      tensorPair (g (P.curve t)) (V (P.curve t)) (fun a => P.frame t a j)=
 69064        tensorPair (g x) (V x) (fun a => F a j) := by
 69065    let f := fun s => tensorPair (g (P.curve s)) (V (P.curve s)) (fun a => P.frame s a j)
 69066    have hd (s : ℝ) (hs : s∈Ioo (-P.radius) P.radius) : HasDerivAt f 0 s :=
 69067      transported_null_pair_derivative U hU g Gamma V hm hgs hg hV hn hgeo P.curve
 69068        (fun r a => P.frame r a j) s (P.curve_mem s hs) (P.tangent s hs)
 69069        (frame_column_transport _ _ P.frame s (P.transport s hs) j)
 69070    have h0 : (0:ℝ)∈Ioo (-P.radius) P.radius :=
 69071      ⟨neg_neg_of_pos P.radius_positive,P.radius_positive⟩
 69072    have he : f t=f 0 := isOpen_Ioo.is_const_of_deriv_eq_zero isPreconnected_Ioo
 69073      (fun s hs => (hd s hs).differentiableAt.differentiableWithinAt)
 69074      (fun s hs => (hd s hs).deriv) ht h0
 69075    simpa only [f,P.curve_zero,P.frame_zero] using he
 69076  
 69077  #print axioms vector_column_pair
 69078  #print axioms pair_curve_derivative
 69079  #print axioms generator_pair_cancellation
 69080  #print axioms frame_column_transport
 69081  #print axioms transported_null_pair_derivative
 69082  #print axioms frame_flow_pair_preserved
 69083  end
 69084  end ChatgptAudit.Screen014
 69085  ''',
 69086      "TGLExt/ScreenTransportODE.lean":
 69087  r'''-- ---------------------------------------------------------------------
 69088  -- PEDRA DA BANCADA CHATGPT — ENTREGA_014 (05-06/09/2026), transposta em 06/09/2026
 69089  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 69090  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 69091  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 69092  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 69093  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 69094  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 69095  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 69096  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 69097  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 69098  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 69099  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 69100  -- ---------------------------------------------------------------------
 69101  import TGLExt.CovariantNullPreservation
 69102  import Mathlib.Analysis.ODE.ExistUnique
 69103  import Mathlib.Analysis.Matrix.Normed
 69104  
 69105  set_option autoImplicit false
 69106  set_option maxHeartbeats 5000000
 69107  namespace ChatgptAudit.Screen014
 69108  open Matrix Filter Topology Set
 69109  open scoped ContDiff Matrix.Norms.Elementwise
 69110  noncomputable section
 69111  
 69112  abbrev FrameFlowState := Coordinate4 × Tensor4
 69113  
 69114  def transportGenerator (Gamma : ConnectionField4) (V : VectorField4) (x : Coordinate4) : Tensor4 :=
 69115    covariantVectorGradient Gamma V x-connectionAlong Gamma x (V x)
 69116  
 69117  def coupledFrameField (V : VectorField4) (A : TensorField4) (p : FrameFlowState) : FrameFlowState :=
 69118    (V p.1,A p.1*p.2)
 69119  
 69120  theorem transport_generator_smooth (U : Set Coordinate4) (hU : IsOpen U)
 69121      (Gamma : ConnectionField4) (V : VectorField4)
 69122      (hG : SmoothConnectionOn U Gamma) (hV : SmoothVectorOn U V) :
 69123      SmoothMatrixOn U (transportGenerator Gamma V) := by
 69124    have hB := covariantVectorGradient_smooth U hU Gamma V hG hV
 69125    intro a b
 69126    have hL : ContDiffOn ℝ ∞ (fun x => connectionAlong Gamma x (V x) a b) U := by
 69127      change ContDiffOn ℝ ∞ (fun x => ∑ i, V x i*Gamma x i a b) U
 69128      unfold SmoothVectorOn at hV
 69129      unfold SmoothConnectionOn SmoothMatrixOn at hG
 69130      fun_prop
 69131    exact (hB a b).sub hL
 69132  
 69133  theorem coupled_frame_field_c1 (U : Set Coordinate4) (hU : IsOpen U)
 69134      (V : VectorField4) (A : TensorField4) (hV : SmoothVectorOn U V)
 69135      (hA : SmoothMatrixOn U A) (x : Coordinate4) (hx : x∈U) (F : Tensor4) :
 69136      ContDiffAt ℝ 1 (coupledFrameField V A) (x,F) := by
 69137    have hv (a : Fin 4) : ContDiffAt ℝ 1 (fun p : FrameFlowState => V p.1 a) (x,F) :=
 69138      (((hV a x hx).contDiffAt (hU.mem_nhds hx)).of_le (by simp)).comp (x,F) contDiffAt_fst
 69139    have ha (a b : Fin 4) : ContDiffAt ℝ 1 (fun p : FrameFlowState => A p.1 a b) (x,F) :=
 69140      (((hA a b x hx).contDiffAt (hU.mem_nhds hx)).of_le (by simp)).comp (x,F) contDiffAt_fst
 69141    have hf (a b : Fin 4) : ContDiffAt ℝ 1 (fun p : FrameFlowState => p.2 a b) (x,F) := by
 69142      fun_prop
 69143    apply ContDiffAt.prodMk (contDiffAt_pi.2 hv)
 69144    apply contDiffAt_pi.2
 69145    intro a
 69146    apply contDiffAt_pi.2
 69147    intro b
 69148    change ContDiffAt ℝ 1 (fun p : FrameFlowState => ∑ i, A p.1 a i*p.2 i b) (x,F)
 69149    simp only [Fin.sum_univ_four]
 69150    exact ((((ha a 0).mul (hf 0 b)).add ((ha a 1).mul (hf 1 b))).add
 69151      ((ha a 2).mul (hf 2 b))).add ((ha a 3).mul (hf 3 b))
 69152  
 69153  theorem eventually_symmetric_interval (P : ℝ → Prop) (hP : ∀ᶠ t in 𝓝 (0:ℝ), P t) :
 69154      ∃ radius > (0:ℝ), ∀ t∈Ioo (-radius) radius, P t := by
 69155    obtain ⟨radius,hr,hball⟩ := Metric.mem_nhds_iff.mp hP
 69156    refine ⟨radius,hr,?_⟩
 69157    intro t ht
 69158    apply hball
 69159    simpa only [Metric.mem_ball,Real.dist_eq,sub_zero,abs_lt,Set.mem_Ioo] using ht
 69160  
 69161  theorem matrix_derivative_components (F : ℝ → Tensor4) (dF : Tensor4) (t : ℝ)
 69162      (hF : HasDerivAt F dF t) : HasMatrixDerivAt F dF t := by
 69163    intro a b
 69164    exact hasDerivAt_pi.mp (hasDerivAt_pi.mp hF a) b
 69165  
 69166  structure LocalFrameFlow (U : Set Coordinate4) (V : VectorField4) (A : TensorField4)
 69167      (x : Coordinate4) (F : Tensor4) where
 69168    radius : ℝ
 69169    radius_positive : 0 < radius
 69170    curve : ℝ → Coordinate4
 69171    frame : ℝ → Tensor4
 69172    curve_zero : curve 0=x
 69173    frame_zero : frame 0=F
 69174    curve_mem : ∀ t∈Ioo (-radius) radius, curve t∈U
 69175    tangent : ∀ t∈Ioo (-radius) radius, HasDerivAt curve (V (curve t)) t
 69176    transport : ∀ t∈Ioo (-radius) radius, HasMatrixDerivAt frame (A (curve t)*frame t) t
 69177  
 69178  def localFrameFlow (U : Set Coordinate4) (hU : IsOpen U)
 69179      (V : VectorField4) (A : TensorField4) (hV : SmoothVectorOn U V)
 69180      (hA : SmoothMatrixOn U A) (x : Coordinate4) (hx : x∈U) (F : Tensor4) :
 69181      LocalFrameFlow U V A x F := by
 69182    apply Classical.choice
 69183    obtain ⟨alpha,ha0,epsilon,he,halpha⟩ :=
 69184      (coupled_frame_field_c1 U hU V A hV hA x hx F).exists_forall_mem_closedBall_exists_eq_forall_mem_Ioo_hasDerivAt₀ 0
 69185    have h0 : (0:ℝ)∈Ioo (0-epsilon) (0+epsilon) := by constructor <;> linarith
 69186    have hcont : ContinuousAt (fun t => (alpha t).1) 0 :=
 69187      continuous_fst.continuousAt.comp (halpha 0 h0).continuousAt
 69188    have hmem : ∀ᶠ t in 𝓝 (0:ℝ), (alpha t).1∈U := by
 69189      apply hcont.eventually
 69190      change U∈𝓝 ((alpha 0).1)
 69191      rw [ha0]
 69192      exact hU.mem_nhds hx
 69193    have hg : ∀ᶠ t in 𝓝 (0:ℝ), t∈Ioo (0-epsilon) (0+epsilon) ∧ (alpha t).1∈U := by
 69194      filter_upwards [Ioo_mem_nhds h0.1 h0.2,hmem] with t ht hm
 69195      exact ⟨ht,hm⟩
 69196    obtain ⟨r,hr,hgood⟩ := eventually_symmetric_interval _ hg
 69197    refine ⟨{
 69198      radius := r
 69199      radius_positive := hr
 69200      curve := fun t => (alpha t).1
 69201      frame := fun t => (alpha t).2
 69202      curve_zero := congrArg Prod.fst ha0
 69203      frame_zero := congrArg Prod.snd ha0
 69204      curve_mem := fun t ht => (hgood t ht).2
 69205      tangent := ?_
 69206      transport := ?_ }⟩
 69207    · intro t ht
 69208      exact (ContinuousLinearMap.fst ℝ Coordinate4 Tensor4).hasFDerivAt.comp_hasDerivAt t
 69209        (halpha t (hgood t ht).1)
 69210    · intro t ht
 69211      apply matrix_derivative_components
 69212      exact (ContinuousLinearMap.snd ℝ Coordinate4 Tensor4).hasFDerivAt.comp_hasDerivAt t
 69213        (halpha t (hgood t ht).1)
 69214  
 69215  theorem local_frame_flow_continuous_zero (U : Set Coordinate4) (V : VectorField4)
 69216      (A : TensorField4) (x : Coordinate4) (F : Tensor4) (P : LocalFrameFlow U V A x F) :
 69217      ContinuousAt P.curve 0 ∧ (∀ a b, ContinuousAt (fun t => P.frame t a b) 0) := by
 69218    have h0 : (0:ℝ)∈Ioo (-P.radius) P.radius :=
 69219      ⟨neg_neg_of_pos P.radius_positive,P.radius_positive⟩
 69220    exact ⟨(P.tangent 0 h0).continuousAt,fun a b => (P.transport 0 h0 a b).continuousAt⟩
 69221  
 69222  theorem ordinary_velocity_generator (Gamma : ConnectionField4) (V : VectorField4)
 69223      (x : Coordinate4) (a : Fin 4) :
 69224      fderiv ℝ (fun y => V y a) x (V x)=(transportGenerator Gamma V x).mulVec (V x) a := by
 69225    rw [← scalarAlong_eq_fderiv V (fun y => V y a) x]
 69226    simp only [scalarAlong,transportGenerator,covariantVectorGradient,covariantVectorDerivative,
 69227      vectorPartial,connectionAlong,Matrix.mulVec,dotProduct,Matrix.sub_apply,Matrix.add_apply,
 69228      Matrix.smul_apply,smul_eq_mul,Pi.add_apply,Fin.sum_univ_four]
 69229    ring
 69230  
 69231  theorem velocity_along_flow_derivative (Gamma : ConnectionField4) (V : VectorField4)
 69232      (curve : ℝ → Coordinate4) (t : ℝ)
 69233      (hV : ∀ a, DifferentiableAt ℝ (fun y => V y a) (curve t))
 69234      (hc : HasDerivAt curve (V (curve t)) t) :
 69235      HasDerivAt (fun s => V (curve s))
 69236        ((transportGenerator Gamma V (curve t)).mulVec (V (curve t))) t := by
 69237    apply hasDerivAt_pi.2
 69238    intro a
 69239    have hd := (hV a).hasFDerivAt.comp_hasDerivAt t hc
 69240    rw [ordinary_velocity_generator] at hd
 69241    exact hd
 69242  
 69243  #print axioms transport_generator_smooth
 69244  #print axioms coupled_frame_field_c1
 69245  #print axioms eventually_symmetric_interval
 69246  #print axioms matrix_derivative_components
 69247  #print axioms localFrameFlow
 69248  #print axioms local_frame_flow_continuous_zero
 69249  #print axioms ordinary_velocity_generator
 69250  #print axioms velocity_along_flow_derivative
 69251  end
 69252  end ChatgptAudit.Screen014
 69253  ''',
 69254      "TGLExt/TransportedScreenControls.lean":
 69255  r'''-- ---------------------------------------------------------------------
 69256  -- PEDRA DA BANCADA CHATGPT — ENTREGA_014 (05-06/09/2026), transposta em 06/09/2026
 69257  -- Lote 007..023: habitante GLOBAL periodico da esperanca do centralizador; cauda nao ciclica;
 69258  --   obstrucoes de Borchers e da assinatura; e a camada GEOMETRICA GERAL em carta: tensores,
 69259  --   conexao de Levi-Civita, curvatura, Bianchi, Einstein geometrico + conservacao, Raychaudhuri,
 69260  --   Clausius local <=> balanco nulo de Ricci, telas/congruencias nulas construidas, area e calor,
 69261  --   entropia relativa, dinamica unitaria, covetor de materia. Estatuto [REAL / INPUT / OPEN]:
 69262  --   Clausius, a metrica lorentziana, H3 dinamico, assinatura e globalizacao seguem INPUT/OPEN.
 69263  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 100% nas 17 entregas; 17/17
 69264  --   auditores da bancada exit 0; recompilacao INDEPENDENTE 116/116 exit 0, todos os axiomas no
 69265  --   trio [propext, Classical.choice, Quot.sound]; zero sorry/warning; enunciados lidos.
 69266  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports; nada mais.
 69267  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 69268  -- ---------------------------------------------------------------------
 69269  import TGLExt.TransportedScreenExistence
 69270  import TGLExt.ScreenImportIntegration
 69271  
 69272  set_option autoImplicit false
 69273  set_option maxHeartbeats 6000000
 69274  set_option maxRecDepth 4096
 69275  namespace ChatgptAudit.Screen014
 69276  open Matrix TGLExt Filter Topology Set
 69277  open scoped ContDiff Matrix.Norms.Elementwise
 69278  noncomputable section
 69279  
 69280  theorem zero_generator_frames_constant (V : VectorField4) (x : Coordinate4) (F : Tensor4)
 69281      (P : LocalFrameFlow univ V (fun _ => 0) x F)
 69282      (t : ℝ) (ht : t∈Ioo (-P.radius) P.radius) : P.frame t=F := by
 69283    have h0 : (0:ℝ)∈Ioo (-P.radius) P.radius :=
 69284      ⟨neg_neg_of_pos P.radius_positive,P.radius_positive⟩
 69285    ext a b
 69286    have hd (s : ℝ) (hs : s∈Ioo (-P.radius) P.radius) :
 69287        HasDerivAt (fun r => P.frame r a b) 0 s := by
 69288      have h := P.transport s hs a b
 69289      simpa only [Matrix.zero_mul,Matrix.zero_apply] using h
 69290    have he := isOpen_Ioo.is_const_of_deriv_eq_zero isPreconnected_Ioo
 69291      (fun s hs => (hd s hs).differentiableAt.differentiableWithinAt)
 69292      (fun s hs => (hd s hs).deriv) ht h0
 69293    simpa only [P.frame_zero] using he
 69294  
 69295  theorem flat_frame_flow_control :
 69296      ∃ P : LocalFrameFlow univ (fun _ => horizonControlDirection) (fun _ => 0)
 69297        0 ChatgptAudit.flatNullFrame,
 69298        ∀ t∈Ioo (-P.radius) P.radius, screenColumns (P.frame t)=flatScreenVectors := by
 69299    let P := localFrameFlow univ isOpen_univ (fun _ => horizonControlDirection) (fun _ => 0)
 69300      (fun _ => contDiffOn_const) (fun _ _ => contDiffOn_const) 0 (mem_univ _) ChatgptAudit.flatNullFrame
 69301    refine ⟨P,?_⟩
 69302    intro t ht
 69303    rw [zero_generator_frames_constant _ _ _ P t ht]
 69304    rfl
 69305  
 69306  def expandingFactor (x : Coordinate4) : ℝ := Real.exp (-2*x 0)
 69307  def expandingNullVelocity (x : Coordinate4) : Coordinate4 := expandingFactor x • horizonControlDirection
 69308  def expandingGradientMatrix : Tensor4 := !![-1,1,0,0; -1,1,0,0; 0,0,1,0; 0,0,0,1]
 69309  
 69310  theorem expanding_factor_partial (x : Coordinate4) (i : Fin 4) :
 69311      coordinatePartial expandingFactor x i=
 69312        -2*expandingFactor x*(Pi.single i (1:ℝ) : Coordinate4) 0 := by
 69313    have hf := ((hasFDerivAt_apply (𝕜 := ℝ) 0 x).const_mul (-2:ℝ)).exp
 69314    unfold coordinatePartial expandingFactor
 69315    rw [hf.fderiv]
 69316    simp only [_root_.smul_apply,smul_eq_mul,ContinuousLinearMap.proj_apply]
 69317    ring
 69318  
 69319  theorem expanding_velocity_partial (x : Coordinate4) (i : Fin 4) :
 69320      vectorPartial expandingNullVelocity x i=
 69321        (-2*expandingFactor x*(Pi.single i (1:ℝ) : Coordinate4) 0) • horizonControlDirection := by
 69322    have hf : DifferentiableAt ℝ expandingFactor x :=
 69323      (((hasFDerivAt_apply (𝕜 := ℝ) 0 x).const_mul (-2:ℝ)).exp).differentiableAt
 69324    funext a
 69325    change coordinatePartial (fun y => expandingFactor y*horizonControlDirection a) x i=_
 69326    rw [coordinatePartial_mul expandingFactor (fun _ => horizonControlDirection a) x hf
 69327      (differentiableAt_const _) i,expanding_factor_partial]
 69328    simp [coordinatePartial]
 69329  
 69330  theorem expanding_velocity_gradient (x : Coordinate4) :
 69331      covariantVectorGradient controlConformalConnection expandingNullVelocity x=
 69332        expandingFactor x • expandingGradientMatrix := by
 69333    ext a i
 69334    simp only [covariantVectorGradient,covariantVectorDerivative,expanding_velocity_partial]
 69335    fin_cases a <;> fin_cases i <;>
 69336      norm_num [expandingNullVelocity,expandingGradientMatrix,controlConformalConnection,
 69337        horizonControlDirection,Matrix.mulVec,dotProduct,Fin.sum_univ_four,Pi.single_apply,
 69338        Matrix.cons_val_two,Matrix.cons_val_three,Fin.isValue] <;> ring
 69339  
 69340  theorem expanding_velocity_null (x : Coordinate4) :
 69341      tensorQuad (controlConformalMetric x) (expandingNullVelocity x)=0 := by
 69342    simp [expandingNullVelocity,controlConformalMetric,horizonControlDirection,tensorQuad,
 69343      eta4,Matrix.mulVec,dotProduct,Fin.sum_univ_four,Matrix.cons_val_two,Matrix.cons_val_three]
 69344  
 69345  theorem expanding_velocity_geodesic (x : Coordinate4) :
 69346      vectorAcceleration controlConformalConnection expandingNullVelocity x=0 := by
 69347    unfold vectorAcceleration
 69348    rw [expanding_velocity_gradient]
 69349    ext a
 69350    fin_cases a <;>
 69351      simp [expandingNullVelocity,expandingGradientMatrix,horizonControlDirection,
 69352        Matrix.mulVec,dotProduct,Fin.sum_univ_four,Matrix.cons_val_two,Matrix.cons_val_three]
 69353  
 69354  theorem expanding_velocity_expansion (x : Coordinate4) :
 69355      vectorExpansion controlConformalConnection expandingNullVelocity x=2*expandingFactor x := by
 69356    unfold vectorExpansion
 69357    rw [expanding_velocity_gradient]
 69358    simp [expandingGradientMatrix,Matrix.trace,Matrix.diag,Fin.sum_univ_four,
 69359      Matrix.cons_val_two,Matrix.cons_val_three]
 69360    ring
 69361  
````
