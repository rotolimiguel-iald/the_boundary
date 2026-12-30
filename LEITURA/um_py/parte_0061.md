<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 61 de 542 · reading edition, part 61 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 77.132 a 78.584 do um.py; bytes [4341117, 4410892) da fonte (o original exato desta faixa: `curl -L -r 4341117-4410891 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0060.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0062.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0061.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 77132  -- A ESPERANCA DO CENTRALIZADOR: habitante LOCAL (pinching espectral de cada
 77133  --   andar entra no centralizador GLOBAL de omega; into/fixes/ortho; unico) e
 77134  --   habitante TRACIAL do contrato original (w=1/2: M_omega = M, E = id);
 77135  --   invariancia de sitios sob sigma_t para TODO t (caudas nunca comprimem
 77136  --   estritamente); ponte: todo habitante global RESTRINGE-SE ao pinching.
 77137  -- Auditoria da gerencia (sessao d554e796): hashes 14/14 + manifesto 408/408;
 77138  --   recompilacao independente 5/5 exit 0; 34/34 no trio
 77139  --   [propext, Classical.choice, Quot.sound]; zero sorry/warning.
 77140  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports da
 77141  --   bancada; nada mais. Namespace ChatgptAudit = procedencia.
 77142  -- [OPEN] declarados pela bancada: habitante global NAO tracial (parede exata:
 77143  --   operador medio do periodo + comutacao da media com E_N); nao-ciclicidade
 77144  --   da cauda em Lean; translacao de energia positiva nao trivial.
 77145  -- NAO move gate; nao e fisica. NOT_FALSIFIED nunca e CONFIRMED.
 77146  -- ---------------------------------------------------------------------
 77147  import TGLExt.CentralizerLocal
 77148  import TGLExt.ChainPrefix
 77149  
 77150  set_option autoImplicit false
 77151  set_option maxHeartbeats 1000000
 77152  namespace ChatgptAudit
 77153  open TGLExt Matrix
 77154  noncomputable section
 77155  variable {P : SiteProfile}
 77156  
 77157  theorem expectationMatrix_pi (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 77158      expectationMatrix P N (towerPi P a) = a :=
 77159    towerPi_injective P N (expectation_fixes N a)
 77160  
 77161  theorem expectationMatrix_star (N : ℕ) (x : TowerHilbert P →L[ℂ] TowerHilbert P)
 77162      (hx : x ∈ theFactorObject P) :
 77163      expectationMatrix P N (star x) = (expectationMatrix P N x)ᴴ := by
 77164    apply towerPi_injective P N
 77165    change towerPi P (expectationMatrix P N (star x)) = towerPi P ((expectationMatrix P N x)ᴴ)
 77166    rw [towerPi_star,← ContinuousLinearMap.star_eq_adjoint]
 77167    exact expectation_star N x hx
 77168  
 77169  theorem pinching_global_ortho (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ)
 77170      (b : TowerHilbert P →L[ℂ] TowerHilbert P) (hb : b ∈ omegaCentralizer P) :
 77171      omegaState P (star b * (towerPi P a - towerPi P (specExpect (towerW P N) a))) = 0 := by
 77172    have hsub : towerPi P a - towerPi P (specExpect (towerW P N) a) =
 77173        towerPi P (a-specExpect (towerW P N) a) := (map_sub (towerPiLinear P N) _ _).symm
 77174    rw [hsub,state_local_right N _ (star b) (star_mem hb.1),expectationMatrix_star N b hb.1]
 77175    exact pinching_state_ortho N a (expectationMatrix P N b)
 77176      (expectation_of_centralizer_is_centralizer N b hb)
 77177  
 77178  structure LocalCentralizerInput (P : SiteProfile) (N : ℕ) where
 77179    E : Matrix (chainIdx N) (chainIdx N) ℂ → (TowerHilbert P →L[ℂ] TowerHilbert P)
 77180    into : ∀ a, E a ∈ omegaCentralizer P
 77181    fixes : ∀ a, towerPi P a ∈ omegaCentralizer P → E a = towerPi P a
 77182    ortho : ∀ a, ∀ b ∈ omegaCentralizer P, omegaState P (star b*(towerPi P a-E a)) = 0
 77183  
 77184  def localCentralizerInput (P : SiteProfile) (N : ℕ) : LocalCentralizerInput P N where
 77185    E := fun a => towerPi P (specExpect (towerW P N) a)
 77186    into := pinching_into_global_centralizer N
 77187    fixes := fun a ha => by rw [pinching_fixes_global_local N a ha]
 77188    ortho := pinching_global_ortho N
 77189  
 77190  theorem local_input_is_spectral (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 77191      (localCentralizerInput P N).E a = towerPi P (specExpect (towerW P N) a) := rfl
 77192  
 77193  theorem local_input_unique (N : ℕ) (F : LocalCentralizerInput P N)
 77194      (a : Matrix (chainIdx N) (chainIdx N) ℂ) : F.E a = (localCentralizerInput P N).E a := by
 77195    let E := localCentralizerInput P N
 77196    have hF := F.into a
 77197    have hE := E.into a
 77198    have hd : F.E a-E.E a ∈ omegaCentralizer P := by
 77199      refine ⟨sub_mem hF.1 hE.1,?_⟩
 77200      intro b hb
 77201      rw [sub_mul,mul_sub,omegaState_sub,omegaState_sub,hF.2 b hb,hE.2 b hb]
 77202    apply sub_eq_zero.mp
 77203    apply omega_definite hd.1
 77204    have hf := F.ortho a _ hd
 77205    have he := E.ortho a _ hd
 77206    have hid : F.E a-E.E a = (towerPi P a-E.E a)-(towerPi P a-F.E a) := by abel
 77207    have hk := congrArg (fun z => omegaState P (star (F.E a-E.E a)*z)) hid
 77208    have hr : omegaState P (star (F.E a-E.E a)*
 77209        ((towerPi P a-E.E a)-(towerPi P a-F.E a))) = 0 := by
 77210      rw [mul_sub,omegaState_sub,he,hf,sub_self]
 77211    exact hk.trans hr
 77212  
 77213  #print axioms expectationMatrix_pi
 77214  #print axioms expectationMatrix_star
 77215  #print axioms pinching_global_ortho
 77216  #print axioms localCentralizerInput
 77217  #print axioms local_input_is_spectral
 77218  #print axioms local_input_unique
 77219  end
 77220  end ChatgptAudit
 77221  ''',
 77222      "TGLExt/TracialCentralizerExpectation.lean":
 77223  r'''-- ---------------------------------------------------------------------
 77224  -- PEDRA DA BANCADA CHATGPT — ENTREGA_006 (05/09/2026), transposta em 05/09/2026
 77225  -- A ESPERANCA DO CENTRALIZADOR: habitante LOCAL (pinching espectral de cada
 77226  --   andar entra no centralizador GLOBAL de omega; into/fixes/ortho; unico) e
 77227  --   habitante TRACIAL do contrato original (w=1/2: M_omega = M, E = id);
 77228  --   invariancia de sitios sob sigma_t para TODO t (caudas nunca comprimem
 77229  --   estritamente); ponte: todo habitante global RESTRINGE-SE ao pinching.
 77230  -- Auditoria da gerencia (sessao d554e796): hashes 14/14 + manifesto 408/408;
 77231  --   recompilacao independente 5/5 exit 0; 34/34 no trio
 77232  --   [propext, Classical.choice, Quot.sound]; zero sorry/warning.
 77233  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports da
 77234  --   bancada; nada mais. Namespace ChatgptAudit = procedencia.
 77235  -- [OPEN] declarados pela bancada: habitante global NAO tracial (parede exata:
 77236  --   operador medio do periodo + comutacao da media com E_N); nao-ciclicidade
 77237  --   da cauda em Lean; translacao de energia positiva nao trivial.
 77238  -- NAO move gate; nao e fisica. NOT_FALSIFIED nunca e CONFIRMED.
 77239  -- ---------------------------------------------------------------------
 77240  import TGLExt.LocalCentralizerExpectation
 77241  import TGLExt.ExpectationProjection
 77242  
 77243  set_option autoImplicit false
 77244  set_option maxHeartbeats 1000000
 77245  namespace ChatgptAudit
 77246  open TGLExt Matrix Filter Topology
 77247  noncomputable section
 77248  variable {P : SiteProfile}
 77249  
 77250  theorem omega_product_inner (x y : TowerHilbert P →L[ℂ] TowerHilbert P) :
 77251      omegaState P (x*y) = inner ℂ (star x (hOmega P)) (y (hOmega P)) := by
 77252    change inner ℂ (hOmega P) (x (y (hOmega P))) =
 77253      inner ℂ (ContinuousLinearMap.adjoint x (hOmega P)) (y (hOmega P))
 77254    rw [ContinuousLinearMap.adjoint_inner_left]
 77255  
 77256  theorem centralizer_from_expectations (x : TowerHilbert P →L[ℂ] TowerHilbert P)
 77257      (hx : x ∈ theFactorObject P)
 77258      (hc : ∀ N, towerExpectation P N x ∈ omegaCentralizer P) : x ∈ omegaCentralizer P := by
 77259    refine ⟨hx,?_⟩
 77260    intro b hb
 77261    have hl : Tendsto (fun N => omegaState P (towerExpectation P N x*b)) atTop
 77262        (nhds (omegaState P (x*b))) := by
 77263      simp only [omega_product_inner,← expectation_star _ x hx]
 77264      exact (expectation_omega_limit (star x)).inner tendsto_const_nhds
 77265    have hr : Tendsto (fun N => omegaState P (b*towerExpectation P N x)) atTop
 77266        (nhds (omegaState P (b*x))) := by
 77267      simp only [omega_product_inner]
 77268      exact tendsto_const_nhds.inner (expectation_omega_limit x)
 77269    have he : (fun N => omegaState P (towerExpectation P N x*b)) =
 77270        (fun N => omegaState P (b*towerExpectation P N x)) :=
 77271      funext (fun N => (hc N).2 b hb)
 77272    rw [he] at hl
 77273    exact tendsto_nhds_unique hl hr
 77274  
 77275  theorem half_profile_weights (hp : ∀ n, P.w n = 1/2) (N : ℕ)
 77276      (i j : chainIdx N) : towerW P N i = towerW P N j := by
 77277    have hs : ∀ n (u v : Fin 2), siteW (P.w n) u = siteW (P.w n) v := by
 77278      intro n u v
 77279      fin_cases u <;> fin_cases v <;> norm_num [siteW,hp]
 77280    induction N with
 77281    | zero => exact hs 0 i j
 77282    | succ n ih =>
 77283      rcases i with ⟨i,u⟩
 77284      rcases j with ⟨j,v⟩
 77285      simp only [towerW,ih i j,hs (n+1) u v]
 77286  
 77287  theorem half_profile_local_centralizer (hp : ∀ n, P.w n = 1/2) (N : ℕ)
 77288      (a : Matrix (chainIdx N) (chainIdx N) ℂ) : towerPi P a ∈ omegaCentralizer P := by
 77289    apply density_commuting_local_is_global_centralizer N a
 77290    ext i j
 77291    simp only [rhoD,Matrix.diagonal_mul,Matrix.mul_diagonal,half_profile_weights hp N i j]
 77292    exact mul_comm _ _
 77293  
 77294  theorem half_profile_centralizer_is_factor (hp : ∀ n, P.w n = 1/2)
 77295      (x : TowerHilbert P →L[ℂ] TowerHilbert P) :
 77296      x ∈ omegaCentralizer P ↔ x ∈ theFactorObject P := by
 77297    constructor
 77298    · exact fun h => h.1
 77299    · intro hx
 77300      exact centralizer_from_expectations x hx (fun N => half_profile_local_centralizer hp N _)
 77301  
 77302  def tracialExpectationInput (P : SiteProfile) (hp : ∀ n, P.w n = 1/2) : ExpectationInput P where
 77303    E := id
 77304    into := fun x hx => (half_profile_centralizer_is_factor hp x).mpr hx
 77305    fixes := fun _ _ => rfl
 77306    ortho := by
 77307      intro a ha b hb
 77308      simp only [id_eq,sub_self,mul_zero]
 77309      simp [omegaState]
 77310  
 77311  theorem tracial_expectation_is_identity (hp : ∀ n, P.w n = 1/2)
 77312      (x : TowerHilbert P →L[ℂ] TowerHilbert P) : (tracialExpectationInput P hp).E x = x := rfl
 77313  
 77314  #print axioms omega_product_inner
 77315  #print axioms centralizer_from_expectations
 77316  #print axioms half_profile_weights
 77317  #print axioms half_profile_local_centralizer
 77318  #print axioms half_profile_centralizer_is_factor
 77319  #print axioms tracialExpectationInput
 77320  #print axioms tracial_expectation_is_identity
 77321  end
 77322  end ChatgptAudit
 77323  ''',
 77324      "TGLExt/SiteModularInvariance.lean":
 77325  r'''-- ---------------------------------------------------------------------
 77326  -- PEDRA DA BANCADA CHATGPT — ENTREGA_006 (05/09/2026), transposta em 05/09/2026
 77327  -- A ESPERANCA DO CENTRALIZADOR: habitante LOCAL (pinching espectral de cada
 77328  --   andar entra no centralizador GLOBAL de omega; into/fixes/ortho; unico) e
 77329  --   habitante TRACIAL do contrato original (w=1/2: M_omega = M, E = id);
 77330  --   invariancia de sitios sob sigma_t para TODO t (caudas nunca comprimem
 77331  --   estritamente); ponte: todo habitante global RESTRINGE-SE ao pinching.
 77332  -- Auditoria da gerencia (sessao d554e796): hashes 14/14 + manifesto 408/408;
 77333  --   recompilacao independente 5/5 exit 0; 34/34 no trio
 77334  --   [propext, Classical.choice, Quot.sound]; zero sorry/warning.
 77335  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports da
 77336  --   bancada; nada mais. Namespace ChatgptAudit = procedencia.
 77337  -- [OPEN] declarados pela bancada: habitante global NAO tracial (parede exata:
 77338  --   operador medio do periodo + comutacao da media com E_N); nao-ciclicidade
 77339  --   da cauda em Lean; translacao de energia positiva nao trivial.
 77340  -- NAO move gate; nao e fisica. NOT_FALSIFIED nunca e CONFIRMED.
 77341  -- ---------------------------------------------------------------------
 77342  import TGLExt.ChainSiteFlow
 77343  import TGLExt.ChainTailClosure
 77344  
 77345  set_option autoImplicit false
 77346  set_option maxHeartbeats 1000000
 77347  namespace ChatgptAudit
 77348  open TGLExt
 77349  noncomputable section
 77350  variable {P : SiteProfile}
 77351  
 77352  theorem modularConjugation_inverse_time (t : ℝ)
 77353      (x : TowerHilbert P →L[ℂ] TowerHilbert P) :
 77354      modularConjugation P (-t) (modularConjugation P t x) = x := by
 77355    ext v
 77356    change modularFlow P (-t) (modularFlow P t
 77357      (x (modularFlow P (-t) (modularFlow P (-(-t)) v)))) = x v
 77358    rw [modularFlow_group,neg_add_cancel,modularFlow_zero_time,
 77359      modularFlow_group,add_neg_cancel,modularFlow_zero_time]
 77360  
 77361  theorem chain_flow_into (t : ℝ) (I : Set ℕ)
 77362      {x : TowerHilbert P →L[ℂ] TowerHilbert P} (hx : x ∈ chainLocalAlgebra P I) :
 77363      modularConjugation P t x ∈ chainLocalAlgebra P I := by
 77364    have h : chainLocalAlgebra P I ≤
 77365        (chainLocalAlgebra P I).comap (StarAlgHomClass.toStarAlgHom (modularConjugation P t)) := by
 77366      apply StarAlgebra.adjoin_le
 77367      rintro a ⟨n,hn,b,rfl⟩
 77368      change modularConjugation P t (siteOperator P n b) ∈ chainLocalAlgebra P I
 77369      rw [modularConjugation_site]
 77370      exact StarAlgebra.subset_adjoin ℂ (chainGenerators P I) ⟨n,hn,_,rfl⟩
 77371    exact h hx
 77372  
 77373  theorem chain_flow_iff (t : ℝ) (I : Set ℕ)
 77374      (x : TowerHilbert P →L[ℂ] TowerHilbert P) :
 77375      x ∈ chainLocalAlgebra P I ↔ modularConjugation P t x ∈ chainLocalAlgebra P I := by
 77376    constructor
 77377    · exact chain_flow_into t I
 77378    · intro hx
 77379      have h := chain_flow_into (-t) I hx
 77380      rwa [modularConjugation_inverse_time] at h
 77381  
 77382  theorem chain_flow_image (t : ℝ) (I : Set ℕ) :
 77383      modularConjugation P t '' (chainLocalAlgebra P I : Set (TowerHilbert P →L[ℂ] TowerHilbert P)) =
 77384      (chainLocalAlgebra P I : Set (TowerHilbert P →L[ℂ] TowerHilbert P)) := by
 77385    ext x
 77386    constructor
 77387    · rintro ⟨a,ha,rfl⟩
 77388      exact chain_flow_into t I ha
 77389    · intro hx
 77390      refine ⟨(modularConjugation P t).symm x,?_,(modularConjugation P t).apply_symm_apply x⟩
 77391      exact (chain_flow_iff t I _).mpr (by simpa using hx)
 77392  
 77393  theorem tail_flow_iff (t : ℝ) (N : ℕ)
 77394      (x : TowerHilbert P →L[ℂ] TowerHilbert P) :
 77395      x ∈ chainTailClosure P N ↔ modularConjugation P t x ∈ chainTailClosure P N := by
 77396    exact centralizer_transport (modularConjugation P t) _
 77397      (centralizer_transport (modularConjugation P t) _ (chain_flow_iff t (Set.Ici N))) x
 77398  
 77399  theorem tail_flow_image (t : ℝ) (N : ℕ) :
 77400      modularConjugation P t '' (chainTailClosure P N : Set (TowerHilbert P →L[ℂ] TowerHilbert P)) =
 77401      (chainTailClosure P N : Set (TowerHilbert P →L[ℂ] TowerHilbert P)) := by
 77402    ext x
 77403    constructor
 77404    · rintro ⟨a,ha,rfl⟩
 77405      exact (tail_flow_iff t N a).mp ha
 77406    · intro hx
 77407      refine ⟨(modularConjugation P t).symm x,?_,(modularConjugation P t).apply_symm_apply x⟩
 77408      exact (tail_flow_iff t N _).mpr (by simpa using hx)
 77409  
 77410  theorem invariant_is_not_strict {X : Type*} (f : X → X) (s : Set X)
 77411      (h : f '' s = s) : ¬ f '' s ⊂ s := by
 77412    rw [h]
 77413    exact lt_irrefl s
 77414  
 77415  theorem tail_never_strict (t : ℝ) (N : ℕ) :
 77416      ¬ modularConjugation P t '' (chainTailClosure P N : Set (TowerHilbert P →L[ℂ] TowerHilbert P)) ⊂
 77417        (chainTailClosure P N : Set (TowerHilbert P →L[ℂ] TowerHilbert P)) :=
 77418    invariant_is_not_strict _ _ (tail_flow_image t N)
 77419  
 77420  #print axioms modularConjugation_inverse_time
 77421  #print axioms chain_flow_into
 77422  #print axioms chain_flow_iff
 77423  #print axioms chain_flow_image
 77424  #print axioms tail_flow_iff
 77425  #print axioms tail_flow_image
 77426  #print axioms invariant_is_not_strict
 77427  #print axioms tail_never_strict
 77428  end
 77429  end ChatgptAudit
 77430  ''',
 77431      "TGLExt/CentralizerContractBridge.lean":
 77432  r'''-- ---------------------------------------------------------------------
 77433  -- PEDRA DA BANCADA CHATGPT — ENTREGA_006 (05/09/2026), transposta em 05/09/2026
 77434  -- A ESPERANCA DO CENTRALIZADOR: habitante LOCAL (pinching espectral de cada
 77435  --   andar entra no centralizador GLOBAL de omega; into/fixes/ortho; unico) e
 77436  --   habitante TRACIAL do contrato original (w=1/2: M_omega = M, E = id);
 77437  --   invariancia de sitios sob sigma_t para TODO t (caudas nunca comprimem
 77438  --   estritamente); ponte: todo habitante global RESTRINGE-SE ao pinching.
 77439  -- Auditoria da gerencia (sessao d554e796): hashes 14/14 + manifesto 408/408;
 77440  --   recompilacao independente 5/5 exit 0; 34/34 no trio
 77441  --   [propext, Classical.choice, Quot.sound]; zero sorry/warning.
 77442  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports da
 77443  --   bancada; nada mais. Namespace ChatgptAudit = procedencia.
 77444  -- [OPEN] declarados pela bancada: habitante global NAO tracial (parede exata:
 77445  --   operador medio do periodo + comutacao da media com E_N); nao-ciclicidade
 77446  --   da cauda em Lean; translacao de energia positiva nao trivial.
 77447  -- NAO move gate; nao e fisica. NOT_FALSIFIED nunca e CONFIRMED.
 77448  -- ---------------------------------------------------------------------
 77449  import TGLExt.LocalCentralizerExpectation
 77450  import TGLExt.ExpectationContractGap
 77451  import TGLExt.SiteModularInvariance
 77452  
 77453  set_option autoImplicit false
 77454  namespace ChatgptAudit
 77455  open TGLExt Matrix
 77456  noncomputable section
 77457  variable {P : SiteProfile}
 77458  
 77459  theorem global_expectation_restricts_to_pinching (F : ExpectationInput P) (N : ℕ)
 77460      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 77461      F.E (towerPi P a) = towerPi P (specExpect (towerW P N) a) := by
 77462    let L : LocalCentralizerInput P N := {
 77463      E := fun a => F.E (towerPi P a)
 77464      into := fun a => F.into _ (towerPi_mem_factor a)
 77465      fixes := fun a ha => F.fixes _ ha
 77466      ortho := fun a b hb => F.ortho _ (towerPi_mem_factor a) b hb }
 77467    exact local_input_unique N L a
 77468  
 77469  theorem global_expectation_differs_from_floor (F : ExpectationInput P)
 77470      (hp : P.w 0 ≠ 1/2) (N : ℕ) :
 77471      ¬ (∀ x ∈ theFactorObject P, F.E x = towerExpectation P N x) := by
 77472    intro h
 77473    exact expectation_not_imported_contract hp N ⟨F,h⟩
 77474  
 77475  theorem shifted_range_invariant
 77476      (theta : (TowerHilbert P →L[ℂ] TowerHilbert P) →
 77477        (TowerHilbert P →L[ℂ] TowerHilbert P))
 77478      (himage : theta '' (theFactorObject P : Set (TowerHilbert P →L[ℂ] TowerHilbert P)) =
 77479        (chainTailClosure P 1 : Set (TowerHilbert P →L[ℂ] TowerHilbert P))) (t : ℝ) :
 77480      modularConjugation P t ''
 77481        (theta '' (theFactorObject P : Set (TowerHilbert P →L[ℂ] TowerHilbert P))) =
 77482        theta '' (theFactorObject P : Set (TowerHilbert P →L[ℂ] TowerHilbert P)) := by
 77483    rw [himage]
 77484    exact tail_flow_image t 1
 77485  
 77486  #print axioms global_expectation_restricts_to_pinching
 77487  #print axioms global_expectation_differs_from_floor
 77488  #print axioms shifted_range_invariant
 77489  end
 77490  end ChatgptAudit
 77491  ''',
 77492      # ===== v313: ENTREGA_003 DA BANCADA CHATGPT (05/09/2026) =====
 77493      # A REDE DA CADEIA: A(I) fiel (isotonia forte), localidade, prefixo=andar,
 77494      # CAUDA ESCALAR (chain_tail_exact), volume q_I aditivo com calibracao
 77495      # omega(q_I)=Sum P(i) e a necessidade da uniformidade provada. [OPEN]
 77496      # declarados: E_I geral; shift global (obstrucao MEDIDA: exige perfil
 77497      # estacionario); inclusao meio-lateral continua. Auditoria: 11/11; 55/55 trio.
 77498      "TGLExt/TowerTailRigidity.lean":
 77499  r'''-- ---------------------------------------------------------------------
 77500  -- PEDRA DA BANCADA CHATGPT — ENTREGA_003 (05/09/2026), transposta em 05/09/2026
 77501  -- A REDE DA CADEIA: intervalos A(I) fieis (isotonia forte A(I)<=A(J) <-> I<=J),
 77502  --   localidade, prefixo=andar, CAUDA ESCALAR (chain_tail_exact), volume q_I aditivo
 77503  --   com calibracao omega(q_I)=Sum P(i) e a NECESSIDADE da uniformidade provada.
 77504  -- Auditoria da gerencia: hashes 17/17; recompilacao 11/11 exit 0; sonda 55/55 trio.
 77505  -- Transposicao MECANICA (cabecalho + prefixo TGLExt. nos imports da bancada).
 77506  -- Namespace ChatgptAudit = procedencia. NAO move gate; nao e fisica.
 77507  -- [OPEN] declarados pela propria bancada: E_I geral; shift global rho (obstrucao
 77508  --   MEDIDA: shift normal nos geradores exige perfil estacionario — contraexemplo
 77509  --   alternado 1/3,2/3); inclusao meio-lateral CONTINUA.
 77510  -- ---------------------------------------------------------------------
 77511  import TGLExt.LevelExpectationFamily
 77512  import Mathlib.Data.Matrix.Basis
 77513  
 77514  set_option autoImplicit false
 77515  set_option maxHeartbeats 800000
 77516  namespace ChatgptAudit
 77517  open TGLExt Matrix Filter Topology
 77518  noncomputable section
 77519  variable {P : SiteProfile}
 77520  
 77521  theorem expectation_commutes_local (N : ℕ)
 77522      (x : TowerHilbert P →L[ℂ] TowerHilbert P) (hx : x ∈ theFactorObject P)
 77523      (a : Matrix (chainIdx N) (chainIdx N) ℂ)
 77524      (hc : towerPi P a * x = x * towerPi P a) :
 77525      towerPi P a * towerExpectation P N x = towerExpectation P N x * towerPi P a := by
 77526    have hl := expectation_bimodular N a 1 x hx
 77527    have hr := expectation_bimodular N 1 a x hx
 77528    simp only [towerPi_one, one_mul, mul_one] at hl hr
 77529    rw [← hl, hc, hr]
 77530  
 77531  theorem expectation_central_scalar (N : ℕ)
 77532      (x : TowerHilbert P →L[ℂ] TowerHilbert P) (hx : x ∈ theFactorObject P)
 77533      (hc : ∀ a : Matrix (chainIdx N) (chainIdx N) ℂ, towerPi P a * x = x * towerPi P a) :
 77534      ∃ c : ℂ, towerExpectation P N x = c • (1 : TowerHilbert P →L[ℂ] TowerHilbert P) := by
 77535    have hm : expectationMatrix P N x ∈ Set.range (Matrix.scalar (chainIdx N)) := by
 77536      apply Matrix.mem_range_scalar_of_commute_single
 77537      intro i j _
 77538      change Matrix.single i j 1 * expectationMatrix P N x = expectationMatrix P N x * Matrix.single i j 1
 77539      apply towerPi_injective P N
 77540      change towerPi P (_ * _) = towerPi P (_ * _)
 77541      rw [towerPi_mul, towerPi_mul]
 77542      exact expectation_commutes_local N x hx _ (hc _)
 77543    obtain ⟨c,he⟩ := hm
 77544    refine ⟨c, ?_⟩
 77545    change towerPi P (expectationMatrix P N x) = _
 77546    rw [← he]
 77547    have hs : Matrix.scalar (chainIdx N) c = c • (1 : Matrix (chainIdx N) (chainIdx N) ℂ) := by
 77548      ext i j
 77549      simp [Matrix.scalar_apply, Matrix.one_apply, Matrix.diagonal_apply, smul_eq_mul]
 77550    rw [hs, towerPi_smul, towerPi_one]
 77551  
 77552  theorem omega_scalar (c : ℂ) :
 77553      omegaState P (c • (1 : TowerHilbert P →L[ℂ] TowerHilbert P)) = c := by
 77554    change inner ℂ (hOmega P) (c • hOmega P) = c
 77555    rw [inner_smul_right, hOmega_inner_self, mul_one]
 77556  
 77557  theorem commutes_all_levels_scalar
 77558      (x : TowerHilbert P →L[ℂ] TowerHilbert P) (hx : x ∈ theFactorObject P)
 77559      (hc : ∀ N (a : Matrix (chainIdx N) (chainIdx N) ℂ), towerPi P a * x = x * towerPi P a) :
 77560      x = omegaState P x • (1 : TowerHilbert P →L[ℂ] TowerHilbert P) := by
 77561    have he : ∀ N, towerExpectation P N x = omegaState P x • (1 : TowerHilbert P →L[ℂ] TowerHilbert P) := by
 77562      intro N
 77563      obtain ⟨c,hc'⟩ := expectation_central_scalar N x hx (hc N)
 77564      have hw := expectation_preserves_state N x
 77565      rw [hc', omega_scalar] at hw
 77566      simpa only [hw] using hc'
 77567    apply factor_eq_of_omega hx ((theFactorObject P).smul_mem (one_mem _) _)
 77568    have ht := expectation_omega_limit x
 77569    simp only [he] at ht
 77570    exact tendsto_nhds_unique ht tendsto_const_nhds
 77571  
 77572  /-- Interface de cauda: inclusão no comutante de cada prefixo. -/
 77573  def prefixCommutingTail (P : SiteProfile) (N : ℕ) : Set (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 77574    {x | x ∈ theFactorObject P ∧ ∀ a : Matrix (chainIdx N) (chainIdx N) ℂ, towerPi P a * x = x * towerPi P a}
 77575  
 77576  theorem tail_intersection_scalar (x : TowerHilbert P →L[ℂ] TowerHilbert P)
 77577      (hx : ∀ N, x ∈ prefixCommutingTail P N) :
 77578      x = omegaState P x • (1 : TowerHilbert P →L[ℂ] TowerHilbert P) :=
 77579    commutes_all_levels_scalar x (hx 0).1 (fun N => (hx N).2)
 77580  
 77581  #print axioms commutes_all_levels_scalar
 77582  #print axioms tail_intersection_scalar
 77583  end
 77584  end ChatgptAudit
 77585  ''',
 77586      "TGLExt/ChainSiteOperators.lean":
 77587  r'''-- ---------------------------------------------------------------------
 77588  -- PEDRA DA BANCADA CHATGPT — ENTREGA_003 (05/09/2026), transposta em 05/09/2026
 77589  -- A REDE DA CADEIA: intervalos A(I) fieis (isotonia forte A(I)<=A(J) <-> I<=J),
 77590  --   localidade, prefixo=andar, CAUDA ESCALAR (chain_tail_exact), volume q_I aditivo
 77591  --   com calibracao omega(q_I)=Sum P(i) e a NECESSIDADE da uniformidade provada.
 77592  -- Auditoria da gerencia: hashes 17/17; recompilacao 11/11 exit 0; sonda 55/55 trio.
 77593  -- Transposicao MECANICA (cabecalho + prefixo TGLExt. nos imports da bancada).
 77594  -- Namespace ChatgptAudit = procedencia. NAO move gate; nao e fisica.
 77595  -- [OPEN] declarados pela propria bancada: E_I geral; shift global rho (obstrucao
 77596  --   MEDIDA: shift normal nos geradores exige perfil estacionario — contraexemplo
 77597  --   alternado 1/3,2/3); inclusao meio-lateral CONTINUA.
 77598  -- ---------------------------------------------------------------------
 77599  import TGLExt.TowerTailRigidity
 77600  
 77601  set_option autoImplicit false
 77602  set_option maxHeartbeats 800000
 77603  namespace ChatgptAudit
 77604  open TGLExt Matrix
 77605  open scoped Kronecker
 77606  noncomputable section
 77607  variable {P : SiteProfile}
 77608  
 77609  def lastSiteMatrix : (n : ℕ) → Matrix (Fin 2) (Fin 2) ℂ → Matrix (chainIdx n) (chainIdx n) ℂ
 77610    | 0,a => a
 77611    | n+1,a => (1 : Matrix (chainIdx n) (chainIdx n) ℂ) ⊗ₖ a
 77612  
 77613  def siteOperator (P : SiteProfile) (n : ℕ) (a : Matrix (Fin 2) (Fin 2) ℂ) :=
 77614    towerPi P (lastSiteMatrix n a)
 77615  
 77616  theorem siteOperator_mem_factor (n : ℕ) (a : Matrix (Fin 2) (Fin 2) ℂ) :
 77617      siteOperator P n a ∈ theFactorObject P := towerPi_mem_factor _
 77618  
 77619  theorem lastSiteMatrix_star (n : ℕ) (a : Matrix (Fin 2) (Fin 2) ℂ) :
 77620      lastSiteMatrix n aᴴ = (lastSiteMatrix n a)ᴴ := by
 77621    cases n with
 77622    | zero => rfl
 77623    | succ n => simp only [lastSiteMatrix, conjTranspose_kronecker, conjTranspose_one]
 77624  
 77625  theorem siteOperator_star (n : ℕ) (a : Matrix (Fin 2) (Fin 2) ℂ) :
 77626      siteOperator P n aᴴ = star (siteOperator P n a) := by
 77627    unfold siteOperator
 77628    rw [lastSiteMatrix_star, towerPi_star, ContinuousLinearMap.star_eq_adjoint]
 77629  
 77630  theorem towerPi_step {n : ℕ} (a : Matrix (chainIdx n) (chainIdx n) ℂ) :
 77631      towerPi P (towerStep a) = towerPi P a := by
 77632    have h := towerPi_compat (P := P) (Nat.le_succ n) a
 77633    rw [tPush_succ (le_refl n), tPush_self] at h
 77634    exact h
 77635  
 77636  theorem step_commutes_last {n : ℕ} (b : Matrix (chainIdx n) (chainIdx n) ℂ)
 77637      (a : Matrix (Fin 2) (Fin 2) ℂ) :
 77638      towerStep b * lastSiteMatrix (n+1) a = lastSiteMatrix (n+1) a * towerStep b := by
 77639    simp only [towerStep, lastSiteMatrix, ← Matrix.mul_kronecker_mul, one_mul, mul_one]
 77640  
 77641  theorem siteOperators_commute_lt {n m : ℕ} (h : n < m)
 77642      (a b : Matrix (Fin 2) (Fin 2) ℂ) :
 77643      siteOperator P n a * siteOperator P m b = siteOperator P m b * siteOperator P n a := by
 77644    cases m with
 77645    | zero => omega
 77646    | succ m =>
 77647      have hnm : n ≤ m := Nat.le_of_lt_succ h
 77648      change towerPi P (lastSiteMatrix n a) * towerPi P (lastSiteMatrix (m+1) b) =
 77649        towerPi P (lastSiteMatrix (m+1) b) * towerPi P (lastSiteMatrix n a)
 77650      rw [← towerPi_compat hnm (lastSiteMatrix n a), ← towerPi_step]
 77651      rw [← towerPi_mul, ← towerPi_mul, step_commutes_last]
 77652  
 77653  theorem siteOperators_commute {n m : ℕ} (h : n ≠ m)
 77654      (a b : Matrix (Fin 2) (Fin 2) ℂ) :
 77655      siteOperator P n a * siteOperator P m b = siteOperator P m b * siteOperator P n a := by
 77656    rcases lt_or_gt_of_ne h with hlt | hgt
 77657    · exact siteOperators_commute_lt hlt a b
 77658    · exact (siteOperators_commute_lt hgt b a).symm
 77659  
 77660  def chainGenerators (P : SiteProfile) (I : Set ℕ) : Set (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 77661    {x | ∃ n ∈ I, ∃ a : Matrix (Fin 2) (Fin 2) ℂ, x = siteOperator P n a}
 77662  
 77663  def chainLocalAlgebra (P : SiteProfile) (I : Set ℕ) :
 77664      StarSubalgebra ℂ (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 77665    StarAlgebra.adjoin ℂ (chainGenerators P I)
 77666  
 77667  theorem chain_isotony {I J : Set ℕ} (h : I ⊆ J) : chainLocalAlgebra P I ≤ chainLocalAlgebra P J := by
 77668    apply StarAlgebra.adjoin_mono
 77669    rintro x ⟨n,hn,a,rfl⟩
 77670    exact ⟨n,h hn,a,rfl⟩
 77671  
 77672  theorem chain_generators_star {I : Set ℕ} {x : TowerHilbert P →L[ℂ] TowerHilbert P}
 77673      (hx : x ∈ chainGenerators P I) : star x ∈ chainGenerators P I := by
 77674    obtain ⟨n,hn,a,rfl⟩ := hx
 77675    exact ⟨n,hn,aᴴ,(siteOperator_star n a).symm⟩
 77676  
 77677  #print axioms siteOperators_commute
 77678  #print axioms chain_isotony
 77679  end
 77680  end ChatgptAudit
 77681  ''',
 77682      "TGLExt/ChainLocality.lean":
 77683  r'''-- ---------------------------------------------------------------------
 77684  -- PEDRA DA BANCADA CHATGPT — ENTREGA_003 (05/09/2026), transposta em 05/09/2026
 77685  -- A REDE DA CADEIA: intervalos A(I) fieis (isotonia forte A(I)<=A(J) <-> I<=J),
 77686  --   localidade, prefixo=andar, CAUDA ESCALAR (chain_tail_exact), volume q_I aditivo
 77687  --   com calibracao omega(q_I)=Sum P(i) e a NECESSIDADE da uniformidade provada.
 77688  -- Auditoria da gerencia: hashes 17/17; recompilacao 11/11 exit 0; sonda 55/55 trio.
 77689  -- Transposicao MECANICA (cabecalho + prefixo TGLExt. nos imports da bancada).
 77690  -- Namespace ChatgptAudit = procedencia. NAO move gate; nao e fisica.
 77691  -- [OPEN] declarados pela propria bancada: E_I geral; shift global rho (obstrucao
 77692  --   MEDIDA: shift normal nos geradores exige perfil estacionario — contraexemplo
 77693  --   alternado 1/3,2/3); inclusao meio-lateral CONTINUA.
 77694  -- ---------------------------------------------------------------------
 77695  import TGLExt.ChainSiteOperators
 77696  
 77697  set_option autoImplicit false
 77698  set_option maxHeartbeats 800000
 77699  namespace ChatgptAudit
 77700  open TGLExt
 77701  noncomputable section
 77702  variable {P : SiteProfile}
 77703  
 77704  theorem chain_local_mem_factor {I : Set ℕ} {x : TowerHilbert P →L[ℂ] TowerHilbert P}
 77705      (hx : x ∈ chainLocalAlgebra P I) : x ∈ theFactorObject P := by
 77706    have h : chainLocalAlgebra P I ≤ (theFactorObject P).toStarSubalgebra := by
 77707      apply StarAlgebra.adjoin_le
 77708      rintro a ⟨n,hn,b,rfl⟩
 77709      exact siteOperator_mem_factor n b
 77710    exact h hx
 77711  
 77712  theorem chain_generators_commute {I J : Set ℕ} (h : Disjoint I J)
 77713      {x y : TowerHilbert P →L[ℂ] TowerHilbert P}
 77714      (hx : x ∈ chainGenerators P I) (hy : y ∈ chainGenerators P J) : x*y=y*x := by
 77715    obtain ⟨n,hn,a,rfl⟩ := hx
 77716    obtain ⟨m,hm,b,rfl⟩ := hy
 77717    apply siteOperators_commute
 77718    intro he
 77719    subst m
 77720    exact Set.disjoint_left.mp h hn hm
 77721  
 77722  theorem chain_locality {I J : Set ℕ} (h : Disjoint I J)
 77723      {x y : TowerHilbert P →L[ℂ] TowerHilbert P}
 77724      (hx : x ∈ chainLocalAlgebra P I) (hy : y ∈ chainLocalAlgebra P J) : x*y=y*x := by
 77725    have hI : chainLocalAlgebra P I ≤ StarSubalgebra.centralizer ℂ (chainGenerators P J) := by
 77726      apply StarAlgebra.adjoin_le
 77727      intro a ha
 77728      change a ∈ StarSubalgebra.centralizer ℂ (chainGenerators P J)
 77729      rw [StarSubalgebra.mem_centralizer_iff]
 77730      intro b hb
 77731      exact ⟨(chain_generators_commute h ha hb).symm,
 77732        (chain_generators_commute h ha (chain_generators_star hb)).symm⟩
 77733    have hJ : chainLocalAlgebra P J ≤ StarSubalgebra.centralizer ℂ (chainLocalAlgebra P I : Set _) := by
 77734      apply StarAlgebra.adjoin_le
 77735      intro b hb
 77736      change b ∈ StarSubalgebra.centralizer ℂ (chainLocalAlgebra P I : Set _)
 77737      rw [StarSubalgebra.mem_centralizer_iff]
 77738      intro a ha
 77739      have hc := hI ha
 77740      have hs := hI (star_mem ha)
 77741      rw [StarSubalgebra.mem_centralizer_iff] at hc hs
 77742      exact ⟨(hc b hb).1.symm, (hs b hb).1.symm⟩
 77743    have hc := hJ hy
 77744    rw [StarSubalgebra.mem_centralizer_iff] at hc
 77745    exact (hc x hx).1
 77746  
 77747  theorem chain_empty : chainLocalAlgebra P ∅ = ⊥ := by
 77748    unfold chainLocalAlgebra
 77749    have hg : chainGenerators P ∅ = ∅ := by
 77750      ext x
 77751      simp [chainGenerators]
 77752    rw [hg]
 77753    exact le_antisymm (StarAlgebra.adjoin_le (Set.empty_subset _)) bot_le
 77754  
 77755  #print axioms chain_local_mem_factor
 77756  #print axioms chain_locality
 77757  #print axioms chain_empty
 77758  end
 77759  end ChatgptAudit
 77760  ''',
 77761      "TGLExt/ChainPrefix.lean":
 77762  r'''-- ---------------------------------------------------------------------
 77763  -- PEDRA DA BANCADA CHATGPT — ENTREGA_003 (05/09/2026), transposta em 05/09/2026
 77764  -- A REDE DA CADEIA: intervalos A(I) fieis (isotonia forte A(I)<=A(J) <-> I<=J),
 77765  --   localidade, prefixo=andar, CAUDA ESCALAR (chain_tail_exact), volume q_I aditivo
 77766  --   com calibracao omega(q_I)=Sum P(i) e a NECESSIDADE da uniformidade provada.
 77767  -- Auditoria da gerencia: hashes 17/17; recompilacao 11/11 exit 0; sonda 55/55 trio.
 77768  -- Transposicao MECANICA (cabecalho + prefixo TGLExt. nos imports da bancada).
 77769  -- Namespace ChatgptAudit = procedencia. NAO move gate; nao e fisica.
 77770  -- [OPEN] declarados pela propria bancada: E_I geral; shift global rho (obstrucao
 77771  --   MEDIDA: shift normal nos geradores exige perfil estacionario — contraexemplo
 77772  --   alternado 1/3,2/3); inclusao meio-lateral CONTINUA.
 77773  -- ---------------------------------------------------------------------
 77774  import TGLExt.ChainLocality
 77775  
 77776  set_option autoImplicit false
 77777  set_option maxHeartbeats 1000000
 77778  namespace ChatgptAudit
 77779  open TGLExt Matrix
 77780  open scoped Kronecker
 77781  noncomputable section
 77782  variable {P : SiteProfile}
 77783  
 77784  def towerPiLinear (P : SiteProfile) (N : ℕ) :
 77785      Matrix (chainIdx N) (chainIdx N) ℂ →ₗ[ℂ] (TowerHilbert P →L[ℂ] TowerHilbert P) where
 77786    toFun := towerPi P
 77787    map_add' := towerPi_add
 77788    map_smul' := towerPi_smul
 77789  
 77790  theorem towerPi_sum {ι : Type*} (I : Finset ι) {N : ℕ}
 77791      (a : ι → Matrix (chainIdx N) (chainIdx N) ℂ) :
 77792      towerPi P (∑ i ∈ I, a i) = ∑ i ∈ I, towerPi P (a i) :=
 77793    map_sum (towerPiLinear P N) a I
 77794  
 77795  def levelOperatorAlgebra (P : SiteProfile) (N : ℕ) :
 77796      StarSubalgebra ℂ (TowerHilbert P →L[ℂ] TowerHilbert P) where
 77797    carrier := Set.range (fun a : Matrix (chainIdx N) (chainIdx N) ℂ => towerPi P a)
 77798    zero_mem' := ⟨0,(towerPiLinear P N).map_zero⟩
 77799    one_mem' := ⟨1,towerPi_one N⟩
 77800    add_mem' := by rintro x y ⟨a,rfl⟩ ⟨b,rfl⟩; exact ⟨a+b,towerPi_add a b⟩
 77801    mul_mem' := by rintro x y ⟨a,rfl⟩ ⟨b,rfl⟩; exact ⟨a*b,towerPi_mul N a b⟩
 77802    algebraMap_mem' := by
 77803      intro c
 77804      refine ⟨c • 1, ?_⟩
 77805      change towerPi P (c • (1 : Matrix (chainIdx N) (chainIdx N) ℂ)) = _
 77806      rw [towerPi_smul, towerPi_one, Algebra.algebraMap_eq_smul_one]
 77807    star_mem' := by
 77808      rintro x ⟨a,rfl⟩
 77809      exact ⟨aᴴ, by change towerPi P aᴴ = star (towerPi P a); rw [towerPi_star, ContinuousLinearMap.star_eq_adjoint]⟩
 77810  
 77811  theorem matrix_slice_expansion (N : ℕ)
 77812      (x : Matrix (chainIdx (N+1)) (chainIdx (N+1)) ℂ) :
 77813      x = ∑ s : Fin 2, ∑ t : Fin 2, cSlice s t x ⊗ₖ Matrix.single s t (1 : ℂ) := by
 77814    ext ⟨i,s⟩ ⟨j,t⟩
 77815    fin_cases s <;> fin_cases t <;>
 77816      simp [Matrix.sum_apply, Matrix.kroneckerMap_apply, Matrix.single_apply, cSlice, mul_ite]
 77817  
 77818  theorem towerPi_mem_chain_prefix (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 77819      towerPi P a ∈ chainLocalAlgebra P (Set.Iic N) := by
 77820    induction N with
 77821    | zero => exact StarAlgebra.subset_adjoin ℂ _ ⟨0,le_refl 0,a,rfl⟩
 77822    | succ N ih =>
 77823      rw [matrix_slice_expansion N a, towerPi_sum]
 77824      apply (chainLocalAlgebra P (Set.Iic (N+1))).sum_mem
 77825      intro s _
 77826      rw [towerPi_sum]
 77827      apply (chainLocalAlgebra P (Set.Iic (N+1))).sum_mem
 77828      intro t _
 77829      have hleft : towerPi P (towerStep (cSlice s t a)) ∈ chainLocalAlgebra P (Set.Iic (N+1)) := by
 77830        rw [towerPi_step]
 77831        apply chain_isotony (Set.Iic_subset_Iic.mpr (Nat.le_succ N))
 77832        exact ih _
 77833      have hright : towerPi P (lastSiteMatrix (N+1) (Matrix.single s t 1)) ∈
 77834          chainLocalAlgebra P (Set.Iic (N+1)) :=
 77835        StarAlgebra.subset_adjoin ℂ (chainGenerators P (Set.Iic (N+1)))
 77836          ⟨N+1,Nat.le_refl (N+1),Matrix.single s t 1,rfl⟩
 77837      have hmul := (chainLocalAlgebra P (Set.Iic (N+1))).mul_mem hleft hright
 77838      rw [← towerPi_mul] at hmul
 77839      simpa only [towerStep,lastSiteMatrix,← Matrix.mul_kronecker_mul,mul_one,one_mul] using hmul
 77840  
 77841  theorem chain_prefix_eq_level (N : ℕ) :
 77842      chainLocalAlgebra P (Set.Iic N) = levelOperatorAlgebra P N := by
 77843    apply le_antisymm
 77844    · apply StarAlgebra.adjoin_le
 77845      rintro x ⟨n,hn,a,rfl⟩
 77846      exact ⟨tPush hn (lastSiteMatrix n a),towerPi_compat hn _⟩
 77847    · rintro x ⟨a,rfl⟩
 77848      exact towerPi_mem_chain_prefix N a
 77849  
 77850  theorem prefix_expectation_into (N : ℕ) (x : TowerHilbert P →L[ℂ] TowerHilbert P) :
 77851      towerExpectation P N x ∈ chainLocalAlgebra P (Set.Iic N) := by
 77852    rw [chain_prefix_eq_level]
 77853    exact ⟨expectationMatrix P N x,rfl⟩
 77854  
 77855  #print axioms chain_prefix_eq_level
 77856  #print axioms prefix_expectation_into
 77857  end
 77858  end ChatgptAudit
 77859  ''',
 77860      "TGLExt/ChainVolume.lean":
 77861  r'''-- ---------------------------------------------------------------------
 77862  -- PEDRA DA BANCADA CHATGPT — ENTREGA_003 (05/09/2026), transposta em 05/09/2026
 77863  -- A REDE DA CADEIA: intervalos A(I) fieis (isotonia forte A(I)<=A(J) <-> I<=J),
 77864  --   localidade, prefixo=andar, CAUDA ESCALAR (chain_tail_exact), volume q_I aditivo
 77865  --   com calibracao omega(q_I)=Sum P(i) e a NECESSIDADE da uniformidade provada.
 77866  -- Auditoria da gerencia: hashes 17/17; recompilacao 11/11 exit 0; sonda 55/55 trio.
 77867  -- Transposicao MECANICA (cabecalho + prefixo TGLExt. nos imports da bancada).
 77868  -- Namespace ChatgptAudit = procedencia. NAO move gate; nao e fisica.
 77869  -- [OPEN] declarados pela propria bancada: E_I geral; shift global rho (obstrucao
 77870  --   MEDIDA: shift normal nos geradores exige perfil estacionario — contraexemplo
 77871  --   alternado 1/3,2/3); inclusao meio-lateral CONTINUA.
 77872  -- ---------------------------------------------------------------------
 77873  import TGLExt.ChainLocality
 77874  
 77875  set_option autoImplicit false
 77876  set_option maxHeartbeats 800000
 77877  namespace ChatgptAudit
 77878  open TGLExt Matrix
 77879  open scoped Kronecker
 77880  noncomputable section
 77881  variable {P : SiteProfile}
 77882  
 77883  def siteMark (P : SiteProfile) (n : ℕ) : TowerHilbert P →L[ℂ] TowerHilbert P :=
 77884    siteOperator P n (Matrix.single (0 : Fin 2) 0 (1 : ℂ))
 77885  
 77886  theorem siteMark_state (n : ℕ) : omegaState P (siteMark P n) = (P.w n : ℂ) := by
 77887    cases n with
 77888    | zero =>
 77889      change omegaState P (towerPi P (N := 0) (Matrix.single (0 : Fin 2) 0 (1 : ℂ))) = _
 77890      rw [omegaState_pi, tState_single_diag]
 77891      rfl
 77892    | succ n =>
 77893      change omegaState P (towerPi P (N := n+1) ((1 : Matrix (chainIdx n) (chainIdx n) ℂ) ⊗ₖ Matrix.single (0 : Fin 2) 0 (1 : ℂ))) = _
 77894      rw [omegaState_pi (P := P), tState_kron_split P (N := n), tState_one P n, one_mul]
 77895      simp [Matrix.single_apply, siteW]
 77896  
 77897  def chainVolumeObject (P : SiteProfile) (I : Finset ℕ) : TowerHilbert P →L[ℂ] TowerHilbert P :=
 77898    ∑ n ∈ I, siteMark P n
 77899  
 77900  theorem chainVolume_local (I : Finset ℕ) : chainVolumeObject P I ∈ chainLocalAlgebra P (I : Set ℕ) := by
 77901    apply (chainLocalAlgebra P (I : Set ℕ)).sum_mem
 77902    intro n hn
 77903    apply StarAlgebra.subset_adjoin
 77904    exact ⟨n,hn,Matrix.single (0 : Fin 2) 0 (1 : ℂ),rfl⟩
 77905  
 77906  theorem chainVolume_additive (I J : Finset ℕ) (h : Disjoint I J) :
 77907      chainVolumeObject P (I ∪ J) = chainVolumeObject P I + chainVolumeObject P J := by
 77908    exact Finset.sum_union h
 77909  
 77910  theorem omega_sum {ι : Type*} (I : Finset ι) (x : ι → TowerHilbert P →L[ℂ] TowerHilbert P) :
 77911      omegaState P (∑ i ∈ I, x i) = ∑ i ∈ I, omegaState P (x i) := by
 77912    simp [omegaState, inner_sum]
 77913  
 77914  theorem chainVolume_state (I : Finset ℕ) :
 77915      omegaState P (chainVolumeObject P I) = ((∑ n ∈ I, P.w n : ℝ) : ℂ) := by
 77916    rw [chainVolumeObject, omega_sum]
 77917    simp only [siteMark_state, Complex.ofReal_sum]
 77918  
 77919  theorem chainVolume_uniform (p : ℝ) (hp : ∀ n, P.w n = p) (I : Finset ℕ) :
 77920      omegaState P (chainVolumeObject P I) = (p * I.card : ℝ) := by
 77921    rw [chainVolume_state]
 77922    simp only [hp, Finset.sum_const, nsmul_eq_mul, mul_comm]
 77923  
 77924  theorem constant_calibration_forces_uniform (p : ℝ)
 77925      (h : ∀ I : Finset ℕ, omegaState P (chainVolumeObject P I) = (p * I.card : ℝ)) :
 77926      ∀ n, P.w n = p := by
 77927    intro n
 77928    have hs := h {n}
 77929    rw [chainVolume_state] at hs
 77930    simpa using Complex.ofReal_injective hs
 77931  
 77932  theorem no_bounded_positive_count_calibration (C : ℝ) (hC : 0 < C) :
 77933      ¬ (∀ n : ℕ, C * n ≤ 1) := by
 77934    intro h
 77935    obtain ⟨n,hn⟩ := exists_nat_gt (1/C)
 77936    have hc := (div_lt_iff₀ hC).mp hn
 77937    have hb := h n
 77938    nlinarith
 77939  
 77940  #print axioms chainVolume_state
 77941  #print axioms chainVolume_uniform
 77942  #print axioms constant_calibration_forces_uniform
 77943  #print axioms no_bounded_positive_count_calibration
 77944  end
 77945  end ChatgptAudit
 77946  ''',
 77947      "TGLExt/ChainSiteFlow.lean":
 77948  r'''-- ---------------------------------------------------------------------
 77949  -- PEDRA DA BANCADA CHATGPT — ENTREGA_003 (05/09/2026), transposta em 05/09/2026
 77950  -- A REDE DA CADEIA: intervalos A(I) fieis (isotonia forte A(I)<=A(J) <-> I<=J),
 77951  --   localidade, prefixo=andar, CAUDA ESCALAR (chain_tail_exact), volume q_I aditivo
 77952  --   com calibracao omega(q_I)=Sum P(i) e a NECESSIDADE da uniformidade provada.
 77953  -- Auditoria da gerencia: hashes 17/17; recompilacao 11/11 exit 0; sonda 55/55 trio.
 77954  -- Transposicao MECANICA (cabecalho + prefixo TGLExt. nos imports da bancada).
 77955  -- Namespace ChatgptAudit = procedencia. NAO move gate; nao e fisica.
 77956  -- [OPEN] declarados pela propria bancada: E_I geral; shift global rho (obstrucao
 77957  --   MEDIDA: shift normal nos geradores exige perfil estacionario — contraexemplo
 77958  --   alternado 1/3,2/3); inclusao meio-lateral CONTINUA.
 77959  -- ---------------------------------------------------------------------
 77960  import TGLExt.ChainSiteOperators
 77961  
 77962  set_option autoImplicit false
 77963  set_option maxHeartbeats 800000
 77964  namespace ChatgptAudit
 77965  open TGLExt Matrix
 77966  open scoped Kronecker
 77967  noncomputable section
 77968  variable {P : SiteProfile}
 77969  
 77970  def shiftedProfile (P : SiteProfile) : SiteProfile where
 77971    w := fun n => P.w (n+1)
 77972    pos := fun n => P.pos (n+1)
 77973    lt_one := fun n => P.lt_one (n+1)
 77974  
 77975  def siteFlow (P : SiteProfile) (t : ℝ) (n : ℕ)
 77976      (a : Matrix (Fin 2) (Fin 2) ℂ) : Matrix (Fin 2) (Fin 2) ℂ :=
 77977    fun i j => modularPhase t (Real.log (siteW (P.w n) i) - Real.log (siteW (P.w n) j)) * a i j
 77978  
 77979  theorem flow_lastSite (t : ℝ) (n : ℕ) (a : Matrix (Fin 2) (Fin 2) ℂ) :
 77980      flowLevel P t n (lastSiteMatrix n a) = lastSiteMatrix n (siteFlow P t n a) := by
 77981    cases n with
 77982    | zero => rfl
 77983    | succ n =>
 77984      ext ⟨i,u⟩ ⟨j,v⟩
 77985      by_cases hij : i=j
 77986      · subst j
 77987        have hw := ne_of_gt (towerW_pos P n i)
 77988        have hu := ne_of_gt (siteW_pos (P.pos (n+1)) (P.lt_one (n+1)) u)
 77989        have hv := ne_of_gt (siteW_pos (P.pos (n+1)) (P.lt_one (n+1)) v)
 77990        simp only [flowLevel, towerW, Real.log_mul hw hu, Real.log_mul hw hv]
 77991        simp [lastSiteMatrix,Matrix.kroneckerMap_apply,siteFlow]
 77992      · simp [flowLevel,lastSiteMatrix,Matrix.kroneckerMap_apply,Matrix.one_apply_ne hij]
 77993  
 77994  theorem modularConjugation_site (t : ℝ) (n : ℕ) (a : Matrix (Fin 2) (Fin 2) ℂ) :
 77995      modularConjugation P t (siteOperator P n a) = siteOperator P n (siteFlow P t n a) := by
 77996    unfold siteOperator
 77997    rw [modularConjugation_local,flow_lastSite]
 77998  
 77999  theorem shifted_site_flow (t : ℝ) (n : ℕ) (a : Matrix (Fin 2) (Fin 2) ℂ) :
 78000      siteFlow (shiftedProfile P) t n a = siteFlow P t (n+1) a := rfl
 78001  
 78002  theorem shifted_generator_intertwining (t : ℝ) (n : ℕ) (a : Matrix (Fin 2) (Fin 2) ℂ) :
 78003      modularConjugation P t (siteOperator P (n+1) a) =
 78004        siteOperator P (n+1) (siteFlow (shiftedProfile P) t n a) := by
 78005    rw [modularConjugation_site,shifted_site_flow]
 78006  
 78007  theorem uniform_generator_intertwining (hp : ∀ n, P.w (n+1) = P.w n)
 78008      (t : ℝ) (n : ℕ) (a : Matrix (Fin 2) (Fin 2) ℂ) :
 78009      modularConjugation P t (siteOperator P (n+1) a) =
 78010        siteOperator P (n+1) (siteFlow P t n a) := by
 78011    rw [modularConjugation_site]
 78012    apply congrArg (siteOperator P (n+1))
 78013    unfold siteFlow
 78014    rw [hp n]
 78015  
 78016  #print axioms shifted_generator_intertwining
 78017  #print axioms uniform_generator_intertwining
 78018  end
 78019  end ChatgptAudit
 78020  ''',
 78021      "TGLExt/ChainTail.lean":
 78022  r'''-- ---------------------------------------------------------------------
 78023  -- PEDRA DA BANCADA CHATGPT — ENTREGA_003 (05/09/2026), transposta em 05/09/2026
 78024  -- A REDE DA CADEIA: intervalos A(I) fieis (isotonia forte A(I)<=A(J) <-> I<=J),
 78025  --   localidade, prefixo=andar, CAUDA ESCALAR (chain_tail_exact), volume q_I aditivo
 78026  --   com calibracao omega(q_I)=Sum P(i) e a NECESSIDADE da uniformidade provada.
 78027  -- Auditoria da gerencia: hashes 17/17; recompilacao 11/11 exit 0; sonda 55/55 trio.
 78028  -- Transposicao MECANICA (cabecalho + prefixo TGLExt. nos imports da bancada).
 78029  -- Namespace ChatgptAudit = procedencia. NAO move gate; nao e fisica.
 78030  -- [OPEN] declarados pela propria bancada: E_I geral; shift global rho (obstrucao
 78031  --   MEDIDA: shift normal nos geradores exige perfil estacionario — contraexemplo
 78032  --   alternado 1/3,2/3); inclusao meio-lateral CONTINUA.
 78033  -- ---------------------------------------------------------------------
 78034  import TGLExt.ChainPrefix
 78035  
 78036  set_option autoImplicit false
 78037  set_option maxHeartbeats 800000
 78038  namespace ChatgptAudit
 78039  open TGLExt
 78040  noncomputable section
 78041  variable {P : SiteProfile}
 78042  
 78043  def chainTailClosure (P : SiteProfile) (N : ℕ) :
 78044      StarSubalgebra ℂ (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 78045    StarSubalgebra.centralizer ℂ
 78046      ((StarSubalgebra.centralizer ℂ (chainLocalAlgebra P (Set.Ici N) : Set (TowerHilbert P →L[ℂ] TowerHilbert P)) :
 78047        StarSubalgebra ℂ (TowerHilbert P →L[ℂ] TowerHilbert P)) : Set (TowerHilbert P →L[ℂ] TowerHilbert P))
 78048  
 78049  theorem prefix_mem_tail_commutant (N : ℕ)
 78050      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 78051      towerPi P a ∈ StarSubalgebra.centralizer ℂ (chainLocalAlgebra P (Set.Ici (N+1)) : Set _) := by
 78052    have hd : Disjoint (Set.Iic N) (Set.Ici (N+1)) := by
 78053      rw [Set.disjoint_left]
 78054      intro k hk hl
 78055      change k ≤ N at hk
 78056      change N+1 ≤ k at hl
 78057      omega
 78058    rw [StarSubalgebra.mem_centralizer_iff]
 78059    intro b hb
 78060    exact ⟨(chain_locality hd (towerPi_mem_chain_prefix N a) hb).symm,
 78061      (chain_locality hd (towerPi_mem_chain_prefix N a) (star_mem hb)).symm⟩
 78062  
 78063  theorem chain_tail_intersection_scalar (x : TowerHilbert P →L[ℂ] TowerHilbert P)
 78064      (hx : x ∈ theFactorObject P) (ht : ∀ N, x ∈ chainTailClosure P N) :
 78065      x = omegaState P x • (1 : TowerHilbert P →L[ℂ] TowerHilbert P) := by
 78066    apply commutes_all_levels_scalar x hx
 78067    intro N a
 78068    have h := ht (N+1)
 78069    change x ∈ StarSubalgebra.centralizer ℂ
 78070      ((StarSubalgebra.centralizer ℂ (chainLocalAlgebra P (Set.Ici (N+1)) : Set (TowerHilbert P →L[ℂ] TowerHilbert P)) :
 78071        StarSubalgebra ℂ (TowerHilbert P →L[ℂ] TowerHilbert P)) : Set (TowerHilbert P →L[ℂ] TowerHilbert P)) at h
 78072    rw [StarSubalgebra.mem_centralizer_iff] at h
 78073    exact (h (towerPi P a) (prefix_mem_tail_commutant N a)).1
 78074  
 78075  theorem chain_tail_intersection_iff (x : TowerHilbert P →L[ℂ] TowerHilbert P) :
 78076      (x ∈ theFactorObject P ∧ ∀ N, x ∈ chainTailClosure P N) ↔
 78077      ∃ c : ℂ, x = c • (1 : TowerHilbert P →L[ℂ] TowerHilbert P) := by
 78078    constructor
 78079    · rintro ⟨hx,ht⟩
 78080      exact ⟨omegaState P x,chain_tail_intersection_scalar x hx ht⟩
 78081    · rintro ⟨c,rfl⟩
 78082      exact ⟨(theFactorObject P).smul_mem (one_mem _) c,
 78083        fun N => (chainTailClosure P N).smul_mem (one_mem _) c⟩
 78084  
 78085  #print axioms chain_tail_intersection_iff
 78086  end
 78087  end ChatgptAudit
 78088  ''',
 78089      "TGLExt/ChainVolumePositive.lean":
 78090  r'''-- ---------------------------------------------------------------------
 78091  -- PEDRA DA BANCADA CHATGPT — ENTREGA_003 (05/09/2026), transposta em 05/09/2026
 78092  -- A REDE DA CADEIA: intervalos A(I) fieis (isotonia forte A(I)<=A(J) <-> I<=J),
 78093  --   localidade, prefixo=andar, CAUDA ESCALAR (chain_tail_exact), volume q_I aditivo
 78094  --   com calibracao omega(q_I)=Sum P(i) e a NECESSIDADE da uniformidade provada.
 78095  -- Auditoria da gerencia: hashes 17/17; recompilacao 11/11 exit 0; sonda 55/55 trio.
 78096  -- Transposicao MECANICA (cabecalho + prefixo TGLExt. nos imports da bancada).
 78097  -- Namespace ChatgptAudit = procedencia. NAO move gate; nao e fisica.
 78098  -- [OPEN] declarados pela propria bancada: E_I geral; shift global rho (obstrucao
 78099  --   MEDIDA: shift normal nos geradores exige perfil estacionario — contraexemplo
 78100  --   alternado 1/3,2/3); inclusao meio-lateral CONTINUA.
 78101  -- ---------------------------------------------------------------------
 78102  import TGLExt.ChainVolume
 78103  
 78104  set_option autoImplicit false
 78105  set_option maxHeartbeats 800000
 78106  namespace ChatgptAudit
 78107  open TGLExt Matrix
 78108  open scoped Kronecker
 78109  noncomputable section
 78110  variable {P : SiteProfile}
 78111  
 78112  theorem lastSiteMatrix_mul (n : ℕ) (a b : Matrix (Fin 2) (Fin 2) ℂ) :
 78113      lastSiteMatrix n (a*b) = lastSiteMatrix n a * lastSiteMatrix n b := by
 78114    cases n with
 78115    | zero => rfl
 78116    | succ n => simp only [lastSiteMatrix,← mul_kronecker_mul,one_mul]
 78117  
 78118  theorem siteOperator_mul (n : ℕ) (a b : Matrix (Fin 2) (Fin 2) ℂ) :
 78119      siteOperator P n (a*b) = siteOperator P n a * siteOperator P n b := by
 78120    unfold siteOperator
 78121    rw [lastSiteMatrix_mul,towerPi_mul]
 78122  
 78123  theorem siteMark_star (n : ℕ) : star (siteMark P n) = siteMark P n := by
 78124    unfold siteMark
 78125    rw [← siteOperator_star,single_one_conjT]
 78126  
 78127  theorem siteMark_square (n : ℕ) : siteMark P n * siteMark P n = siteMark P n := by
 78128    unfold siteMark
 78129    rw [← siteOperator_mul,Matrix.single_mul_single_same,one_mul]
 78130  
 78131  theorem siteMark_nonnegative (n : ℕ) : 0 ≤ siteMark P n := by
 78132    have h := star_mul_self_nonneg (siteMark P n)
 78133    rwa [siteMark_star,siteMark_square] at h
 78134  
 78135  theorem chainVolume_nonnegative (I : Finset ℕ) : 0 ≤ chainVolumeObject P I := by
 78136    exact Finset.sum_nonneg (fun n _ => siteMark_nonnegative n)
 78137  
 78138  def normalizedVolumeObject (P : SiteProfile) (I : Finset ℕ) : TowerHilbert P →L[ℂ] TowerHilbert P :=
 78139    ∑ n ∈ I, ((P.w n : ℂ)⁻¹) • siteMark P n
 78140  
 78141  theorem normalizedVolume_state (I : Finset ℕ) :
 78142      omegaState P (normalizedVolumeObject P I) = (I.card : ℂ) := by
 78143    rw [normalizedVolumeObject,omega_sum]
 78144    have h : ∀ n, omegaState P ((P.w n : ℂ)⁻¹ • siteMark P n) = 1 := by
 78145      intro n
 78146      change inner ℂ (hOmega P) ((P.w n : ℂ)⁻¹ • (siteMark P n (hOmega P))) = 1
 78147      rw [inner_smul_right]
 78148      change (P.w n : ℂ)⁻¹ * omegaState P (siteMark P n) = 1
 78149      rw [siteMark_state,inv_mul_cancel₀ (Complex.ofReal_ne_zero.mpr (ne_of_gt (P.pos n)))]
 78150    simp only [h,Finset.sum_const,nsmul_eq_mul,mul_one]
 78151  
 78152  #print axioms chainVolume_nonnegative
 78153  #print axioms normalizedVolume_state
 78154  end
 78155  end ChatgptAudit
 78156  ''',
 78157      "TGLExt/ChainTailClosure.lean":
 78158  r'''-- ---------------------------------------------------------------------
 78159  -- PEDRA DA BANCADA CHATGPT — ENTREGA_003 (05/09/2026), transposta em 05/09/2026
 78160  -- A REDE DA CADEIA: intervalos A(I) fieis (isotonia forte A(I)<=A(J) <-> I<=J),
 78161  --   localidade, prefixo=andar, CAUDA ESCALAR (chain_tail_exact), volume q_I aditivo
 78162  --   com calibracao omega(q_I)=Sum P(i) e a NECESSIDADE da uniformidade provada.
 78163  -- Auditoria da gerencia: hashes 17/17; recompilacao 11/11 exit 0; sonda 55/55 trio.
 78164  -- Transposicao MECANICA (cabecalho + prefixo TGLExt. nos imports da bancada).
 78165  -- Namespace ChatgptAudit = procedencia. NAO move gate; nao e fisica.
 78166  -- [OPEN] declarados pela propria bancada: E_I geral; shift global rho (obstrucao
 78167  --   MEDIDA: shift normal nos geradores exige perfil estacionario — contraexemplo
 78168  --   alternado 1/3,2/3); inclusao meio-lateral CONTINUA.
 78169  -- ---------------------------------------------------------------------
 78170  import TGLExt.ChainTail
 78171  
 78172  set_option autoImplicit false
 78173  namespace ChatgptAudit
 78174  open TGLExt
 78175  noncomputable section
 78176  variable {P : SiteProfile}
 78177  
 78178  theorem chain_tail_mem_factor (N : ℕ) {x : TowerHilbert P →L[ℂ] TowerHilbert P}
 78179      (hx : x ∈ chainTailClosure P N) : x ∈ theFactorObject P := by
 78180    have hsub : (chainLocalAlgebra P (Set.Ici N) : Set (TowerHilbert P →L[ℂ] TowerHilbert P)) ⊆
 78181        (theFactorObject P : Set (TowerHilbert P →L[ℂ] TowerHilbert P)) :=
 78182      fun _ h => chain_local_mem_factor h
 78183    have hfirst := StarSubalgebra.centralizer_le ℂ _ _ hsub
 78184    have hsecond := StarSubalgebra.centralizer_le ℂ _ _ hfirst
 78185    have h := hsecond hx
 78186    change x ∈ ((StarSubalgebra.centralizer ℂ
 78187      ((StarSubalgebra.centralizer ℂ (theFactorObject P : Set (TowerHilbert P →L[ℂ] TowerHilbert P))) :
 78188        Set (TowerHilbert P →L[ℂ] TowerHilbert P))) : Set (TowerHilbert P →L[ℂ] TowerHilbert P)) at h
 78189    rw [StarSubalgebra.coe_centralizer_centralizer,StarMemClass.star_coe_eq,
 78190      Set.union_self,VonNeumannAlgebra.centralizer_centralizer] at h
 78191    exact h
 78192  
 78193  theorem chain_tail_antitone : Antitone (chainTailClosure P) := by
 78194    intro m n hmn
 78195    have hsub := chain_isotony (P := P) (Set.Ici_subset_Ici.mpr hmn)
 78196    exact StarSubalgebra.centralizer_le ℂ _ _
 78197      (StarSubalgebra.centralizer_le ℂ _ _ hsub)
 78198  
 78199  theorem chain_tail_exact (x : TowerHilbert P →L[ℂ] TowerHilbert P) :
 78200      (∀ N, x ∈ chainTailClosure P N) ↔
 78201      ∃ c : ℂ, x = c • (1 : TowerHilbert P →L[ℂ] TowerHilbert P) := by
 78202    constructor
 78203    · intro ht
 78204      exact chain_tail_intersection_iff x |>.mp ⟨chain_tail_mem_factor 0 (ht 0),ht⟩
 78205    · intro h
 78206      exact (chain_tail_intersection_iff x |>.mpr h).2
 78207  
 78208  #print axioms chain_tail_mem_factor
 78209  #print axioms chain_tail_antitone
 78210  #print axioms chain_tail_exact
 78211  end
 78212  end ChatgptAudit
 78213  ''',
 78214      "TGLExt/ChainFaithful.lean":
 78215  r'''-- ---------------------------------------------------------------------
 78216  -- PEDRA DA BANCADA CHATGPT — ENTREGA_003 (05/09/2026), transposta em 05/09/2026
 78217  -- A REDE DA CADEIA: intervalos A(I) fieis (isotonia forte A(I)<=A(J) <-> I<=J),
 78218  --   localidade, prefixo=andar, CAUDA ESCALAR (chain_tail_exact), volume q_I aditivo
 78219  --   com calibracao omega(q_I)=Sum P(i) e a NECESSIDADE da uniformidade provada.
 78220  -- Auditoria da gerencia: hashes 17/17; recompilacao 11/11 exit 0; sonda 55/55 trio.
 78221  -- Transposicao MECANICA (cabecalho + prefixo TGLExt. nos imports da bancada).
 78222  -- Namespace ChatgptAudit = procedencia. NAO move gate; nao e fisica.
 78223  -- [OPEN] declarados pela propria bancada: E_I geral; shift global rho (obstrucao
 78224  --   MEDIDA: shift normal nos geradores exige perfil estacionario — contraexemplo
 78225  --   alternado 1/3,2/3); inclusao meio-lateral CONTINUA.
 78226  -- ---------------------------------------------------------------------
 78227  import TGLExt.ChainVolumePositive
 78228  
 78229  set_option autoImplicit false
 78230  set_option maxHeartbeats 800000
 78231  namespace ChatgptAudit
 78232  open TGLExt Matrix
 78233  open scoped Kronecker
 78234  noncomputable section
 78235  variable {P : SiteProfile}
 78236  
 78237  theorem lastSiteMatrix_injective (n : ℕ) : Function.Injective (lastSiteMatrix n) := by
 78238    intro a b h
 78239    cases n with
 78240    | zero => exact h
 78241    | succ n =>
 78242      let k : chainIdx n := Classical.choice inferInstance
 78243      ext i j
 78244      have he := congrArg (fun m => m (k,i) (k,j)) h
 78245      simpa [lastSiteMatrix,Matrix.kroneckerMap_apply] using he
 78246  
 78247  theorem siteOperator_injective (n : ℕ) : Function.Injective (siteOperator P n) := by
 78248    intro a b h
 78249    exact lastSiteMatrix_injective n (towerPi_injective P n h)
 78250  
 78251  theorem site_noncommutation (n : ℕ) :
 78252      siteOperator P n (Matrix.single 0 0 1) * siteOperator P n (Matrix.single 0 1 1) ≠
 78253      siteOperator P n (Matrix.single 0 1 1) * siteOperator P n (Matrix.single 0 0 1) := by
 78254    intro h
 78255    rw [← siteOperator_mul,← siteOperator_mul] at h
 78256    have he := siteOperator_injective n h
 78257    have hc := congrArg (fun m => m 0 1) he
 78258    norm_num [Matrix.mul_apply,Fin.sum_univ_two,Matrix.single_apply] at hc
 78259  
 78260  theorem site_offdiagonal_not_local {J : Set ℕ} {n : ℕ} (hn : n ∉ J) :
 78261      siteOperator P n (Matrix.single 0 1 1) ∉ chainLocalAlgebra P J := by
 78262    intro hx
 78263    have hd : Disjoint ({n} : Set ℕ) J := Set.disjoint_singleton_left.mpr hn
 78264    have he : siteOperator P n (Matrix.single 0 0 1) ∈ chainLocalAlgebra P {n} :=
 78265      StarAlgebra.subset_adjoin ℂ (chainGenerators P {n}) ⟨n,rfl,_,rfl⟩
 78266    exact site_noncommutation n (chain_locality hd he hx)
 78267  
 78268  theorem chain_order_faithful {I J : Set ℕ} :
 78269      chainLocalAlgebra P I ≤ chainLocalAlgebra P J ↔ I ⊆ J := by
 78270    constructor
 78271    · intro h n hn
 78272      by_contra hj
 78273      exact site_offdiagonal_not_local hj (h
 78274        (StarAlgebra.subset_adjoin ℂ (chainGenerators P I) ⟨n,hn,Matrix.single 0 1 1,rfl⟩))
 78275    · exact chain_isotony
 78276  
 78277  theorem chain_localization_injective : Function.Injective (chainLocalAlgebra P) := by
 78278    intro I J h
 78279    exact Set.Subset.antisymm (chain_order_faithful.mp h.le) (chain_order_faithful.mp h.ge)
 78280  
 78281  #print axioms site_noncommutation
 78282  #print axioms chain_order_faithful
 78283  #print axioms chain_localization_injective
 78284  end
 78285  end ChatgptAudit
 78286  ''',
 78287      # ===== v312: ENTREGA_001 DA BANCADA CHATGPT (05/09/2026) =====
 78288      # A ESPERANCA CONDICIONAL DOS ANDARES: constructedLevelExpectations = o TERMO
 78289      # (8 criterios da ORDEM_001 como campos, todos por prova); a distancia ao
 78290      # contrato importado e TEOREMA (expectation_not_imported_contract; a obstrucao
 78291      # morre exatamente em w(0)=1/2). Auditoria da gerencia: hashes 11/11;
 78292      # recompilacao 8/8 exit 0; axiomas = trio limpo. TUNEL: ORDEM_001/ENTREGA_001.
 78293      "TGLExt/TowerExpectation.lean":
 78294  r'''-- ---------------------------------------------------------------------
 78295  -- PEDRA DA BANCADA CHATGPT — ENTREGA_001 (05/09/2026), transposta em 05/09/2026
 78296  -- A ESPERANCA CONDICIONAL DOS ANDARES: constructedLevelExpectations e o TERMO
 78297  --   (todos os campos por prova); expectation_not_imported_contract mede a
 78298  --   distancia ao contrato importado (obstrucao morre exatamente em w(0)=1/2).
 78299  -- Auditoria da gerencia (sessao d554e796): hashes 11/11; recompilacao
 78300  --   independente 8/8 exit 0; axiomas = [propext, Classical.choice, Quot.sound].
 78301  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports da
 78302  --   bancada; nada mais. Namespace ChatgptAudit = procedencia.
 78303  -- NAO move gate; nao e fisica. NOT_FALSIFIED nunca e CONFIRMED.
 78304  -- ---------------------------------------------------------------------
 78305  import TGLExt.LocalTowerProjections
 78306  import TGLExt.ModularPower
 78307  
 78308  set_option autoImplicit false
 78309  set_option maxHeartbeats 800000
 78310  
 78311  namespace ChatgptAudit
 78312  open TGLExt UniformSpace
 78313  noncomputable section
 78314  variable {P : SiteProfile}
 78315  
 78316  theorem levelEmbedding_injective (P : SiteProfile) (N : ℕ) :
 78317      Function.Injective (levelEmbedding P N) := by
 78318    intro a b h
 78319    have hz : levelEmbedding P N (a-b) = 0 := by rw [map_sub, h, sub_self]
 78320    apply sub_eq_zero.mp
 78321    apply tInner_self_definite P N
 78322    calc
 78323      tInner P N (a-b) (a-b) = inner ℂ
 78324          ((tof P N (a-b) : TowerPre P) : TowerHilbert P)
 78325          ((tof P N (a-b) : TowerPre P) : TowerHilbert P) := by
 78326        rw [Completion.inner_coe]
 78327        exact (innerPre_tof_same N (a-b) (a-b)).symm
 78328      _ = 0 := by change inner ℂ (levelEmbedding P N (a-b)) (levelEmbedding P N (a-b)) = 0; rw [hz, inner_zero_left]
 78329  
 78330  def levelDecode (P : SiteProfile) (N : ℕ) :
 78331      levelSpace P N ≃ₗ[ℂ] Matrix (chainIdx N) (chainIdx N) ℂ :=
 78332    (LinearEquiv.ofInjective (levelEmbedding P N) (levelEmbedding_injective P N)).symm
 78333  
 78334  theorem levelDecode_embedding (N : ℕ) (v : levelSpace P N) :
 78335      levelEmbedding P N (levelDecode P N v) = (v : TowerHilbert P) := by
 78336    exact congrArg Subtype.val
 78337      ((LinearEquiv.ofInjective (levelEmbedding P N) (levelEmbedding_injective P N)).apply_symm_apply v)
 78338  
 78339  def expectationMatrix (P : SiteProfile) (N : ℕ)
 78340      (x : TowerHilbert P →L[ℂ] TowerHilbert P) : Matrix (chainIdx N) (chainIdx N) ℂ :=
 78341    levelDecode P N ⟨levelProject P N (x (hOmega P)), levelProject_mem N _⟩
 78342  
 78343  def towerExpectation (P : SiteProfile) (N : ℕ)
 78344      (x : TowerHilbert P →L[ℂ] TowerHilbert P) : TowerHilbert P →L[ℂ] TowerHilbert P :=
 78345    towerPi P (expectationMatrix P N x)
 78346  
 78347  theorem expectation_omega (N : ℕ) (x : TowerHilbert P →L[ℂ] TowerHilbert P) :
 78348      towerExpectation P N x (hOmega P) = levelProject P N (x (hOmega P)) := by
 78349    rw [towerExpectation, towerPi_omega]
 78350    exact levelDecode_embedding N _
 78351  
 78352  theorem expectation_into (N : ℕ) (x : TowerHilbert P →L[ℂ] TowerHilbert P) :
 78353      ∃ a : Matrix (chainIdx N) (chainIdx N) ℂ, towerExpectation P N x = towerPi P a :=
 78354    ⟨expectationMatrix P N x, rfl⟩
 78355  
 78356  theorem expectation_mem_factor (N : ℕ) (x : TowerHilbert P →L[ℂ] TowerHilbert P) :
 78357      towerExpectation P N x ∈ theFactorObject P := towerPi_mem_factor _
 78358  
 78359  theorem factor_eq_of_omega {x y : TowerHilbert P →L[ℂ] TowerHilbert P}
 78360      (hx : x ∈ theFactorObject P) (hy : y ∈ theFactorObject P)
 78361      (h : x (hOmega P) = y (hOmega P)) : x = y := by
 78362    apply sub_eq_zero.mp
 78363    apply factor_omega_separating ((theFactorObject P).sub_mem hx hy)
 78364    change x (hOmega P) - y (hOmega P) = 0
 78365    exact sub_eq_zero.mpr h
 78366  
 78367  theorem expectation_fixes (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 78368      towerExpectation P N (towerPi P a) = towerPi P a := by
 78369    apply factor_eq_of_omega (expectation_mem_factor _ _) (towerPi_mem_factor _)
 78370    rw [expectation_omega, towerPi_omega]
 78371    exact levelProject_fixed ⟨a,rfl⟩
 78372  
 78373  theorem expectation_idempotent (N : ℕ) (x : TowerHilbert P →L[ℂ] TowerHilbert P) :
 78374      towerExpectation P N (towerExpectation P N x) = towerExpectation P N x :=
 78375    expectation_fixes N _
 78376  
 78377  theorem omega_mem_level (N : ℕ) : hOmega P ∈ levelSpace P N := by
 78378    refine ⟨1, ?_⟩
 78379    change ((tof P N 1 : TowerPre P) : TowerHilbert P) = _
 78380    rw [← tPush_one (Nat.zero_le N), tof_tPush]
 78381    rfl
 78382  
 78383  theorem expectation_preserves_state (N : ℕ) (x : TowerHilbert P →L[ℂ] TowerHilbert P) :
 78384      omegaState P (towerExpectation P N x) = omegaState P x := by
 78385    unfold omegaState
 78386    rw [expectation_omega]
 78387    exact levelProject_inner (omega_mem_level N) _
 78388  
 78389  theorem expectation_add (N : ℕ) (x y : TowerHilbert P →L[ℂ] TowerHilbert P) :
 78390      towerExpectation P N (x+y) = towerExpectation P N x + towerExpectation P N y := by
 78391    apply factor_eq_of_omega (expectation_mem_factor _ _)
 78392      ((theFactorObject P).add_mem (expectation_mem_factor _ _) (expectation_mem_factor _ _))
 78393    simp only [expectation_omega, add_apply, map_add]
 78394  
 78395  theorem expectation_smul (N : ℕ) (c : ℂ) (x : TowerHilbert P →L[ℂ] TowerHilbert P) :
 78396      towerExpectation P N (c • x) = c • towerExpectation P N x := by
 78397    apply factor_eq_of_omega (expectation_mem_factor _ _)
 78398      ((theFactorObject P).smul_mem (expectation_mem_factor _ _) c)
 78399    simp only [expectation_omega, smul_apply, map_smul]
 78400  
 78401  def expectationLinear (P : SiteProfile) (N : ℕ) :
 78402      (TowerHilbert P →L[ℂ] TowerHilbert P) →ₗ[ℂ] (TowerHilbert P →L[ℂ] TowerHilbert P) where
 78403    toFun := towerExpectation P N
 78404    map_add' := expectation_add N
 78405    map_smul' := expectation_smul N
 78406  
 78407  #print axioms expectation_fixes
 78408  #print axioms expectation_idempotent
 78409  #print axioms expectation_preserves_state
 78410  end
 78411  end ChatgptAudit
 78412  ''',
 78413      "TGLExt/ExpectationProjection.lean":
 78414  r'''-- ---------------------------------------------------------------------
 78415  -- PEDRA DA BANCADA CHATGPT — ENTREGA_001 (05/09/2026), transposta em 05/09/2026
 78416  -- A ESPERANCA CONDICIONAL DOS ANDARES: constructedLevelExpectations e o TERMO
 78417  --   (todos os campos por prova); expectation_not_imported_contract mede a
 78418  --   distancia ao contrato importado (obstrucao morre exatamente em w(0)=1/2).
 78419  -- Auditoria da gerencia (sessao d554e796): hashes 11/11; recompilacao
 78420  --   independente 8/8 exit 0; axiomas = [propext, Classical.choice, Quot.sound].
 78421  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports da
 78422  --   bancada; nada mais. Namespace ChatgptAudit = procedencia.
 78423  -- NAO move gate; nao e fisica. NOT_FALSIFIED nunca e CONFIRMED.
 78424  -- ---------------------------------------------------------------------
 78425  import TGLExt.TowerExpectation
 78426  
 78427  set_option autoImplicit false
 78428  set_option maxHeartbeats 800000
 78429  namespace ChatgptAudit
 78430  open TGLExt UniformSpace
 78431  noncomputable section
 78432  variable {P : SiteProfile}
 78433  
 78434  theorem level_inner_ext {N : ℕ} {x y : TowerHilbert P}
 78435      (hx : x ∈ levelSpace P N) (hy : y ∈ levelSpace P N)
 78436      (h : ∀ b ∈ levelSpace P N, inner ℂ b x = inner ℂ b y) : x = y := by
 78437    have hz := h (x-y) ((levelSpace P N).sub_mem hx hy)
 78438    have hzero : inner ℂ (x-y) (x-y) = 0 := by rw [inner_sub_right, hz, sub_self]
 78439    exact sub_eq_zero.mp (inner_self_eq_zero.mp hzero)
 78440  
 78441  theorem project_nested (M N : ℕ) (x : TowerHilbert P) :
 78442      levelProject P M (levelProject P N x) = levelProject P (min M N) x := by
 78443    rcases le_total M N with h | h
 78444    · rw [min_eq_left h]
 78445      apply level_inner_ext (levelProject_mem _ _) (levelProject_mem _ _)
 78446      intro b hb
 78447      rw [levelProject_inner hb, levelProject_inner (levelSpace_mono h hb), levelProject_inner hb]
 78448    · rw [min_eq_right h]
 78449      exact levelProject_fixed (levelSpace_mono h (levelProject_mem _ _))
 78450  
 78451  theorem expectation_tower (M N : ℕ) (x : TowerHilbert P →L[ℂ] TowerHilbert P) :
 78452      towerExpectation P M (towerExpectation P N x) = towerExpectation P (min M N) x := by
 78453    apply factor_eq_of_omega (expectation_mem_factor _ _) (expectation_mem_factor _ _)
 78454    rw [expectation_omega, expectation_omega, expectation_omega, project_nested]
 78455  
 78456  theorem flow_preserves_level (t : ℝ) {N : ℕ} {v : TowerHilbert P}
 78457      (hv : v ∈ levelSpace P N) : modularFlow P t v ∈ levelSpace P N := by
 78458    obtain ⟨a,rfl⟩ := hv
 78459    refine ⟨flowLevel P t N a, ?_⟩
 78460    change _ = modularFlow P t ((tof P N a : TowerPre P) : TowerHilbert P)
 78461    rw [modularFlow_coe, flowPre_tof]
 78462    rfl
 78463  
 78464  theorem flow_inner_transport (t : ℝ) (b x : TowerHilbert P) :
 78465      inner ℂ b (modularFlow P t x) = inner ℂ (modularFlow P (-t) b) x := by
 78466    have h := (modularFlowIsometry P t).inner_map_map (modularFlow P (-t) b) x
 78467    change inner ℂ (modularFlow P t (modularFlow P (-t) b)) (modularFlow P t x) = _ at h
 78468    rw [modularFlow_group, add_neg_cancel, modularFlow_zero_time] at h
 78469    exact h
 78470  
 78471  theorem project_flow_commutes (t : ℝ) (N : ℕ) (x : TowerHilbert P) :
 78472      levelProject P N (modularFlow P t x) = modularFlow P t (levelProject P N x) := by
 78473    apply level_inner_ext (levelProject_mem _ _) (flow_preserves_level _ (levelProject_mem _ _))
 78474    intro b hb
 78475    rw [levelProject_inner hb, flow_inner_transport, flow_inner_transport,
 78476      levelProject_inner (flow_preserves_level _ hb)]
 78477  
 78478  theorem expectation_flow_commutes (t : ℝ) (N : ℕ)
 78479      (x : TowerHilbert P →L[ℂ] TowerHilbert P) :
 78480      modularConjugation P t (towerExpectation P N x) =
 78481        towerExpectation P N (modularConjugation P t x) := by
 78482    apply factor_eq_of_omega
 78483      ((modularConjugation_preserves_factor P t _).mp (expectation_mem_factor _ _))
 78484      (expectation_mem_factor _ _)
 78485    rw [expectation_omega]
 78486    change modularFlow P t (towerExpectation P N x (modularFlow P (-t) (hOmega P))) =
 78487      levelProject P N (modularFlow P t (x (modularFlow P (-t) (hOmega P))))
 78488    rw [modularFlow_fixes_omega, expectation_omega, project_flow_commutes]
 78489  
 78490  theorem expectation_omega_limit (x : TowerHilbert P →L[ℂ] TowerHilbert P) :
 78491      Filter.Tendsto (fun N => towerExpectation P N x (hOmega P)) Filter.atTop
 78492        (nhds (x (hOmega P))) := by
 78493    simpa only [expectation_omega] using levelProject_tendsto (x (hOmega P))
 78494  
 78495  #print axioms expectation_tower
 78496  #print axioms expectation_flow_commutes
 78497  #print axioms expectation_omega_limit
 78498  end
 78499  end ChatgptAudit
 78500  ''',
 78501      "TGLExt/ExpectationBounded.lean":
 78502  r'''-- ---------------------------------------------------------------------
 78503  -- PEDRA DA BANCADA CHATGPT — ENTREGA_001 (05/09/2026), transposta em 05/09/2026
 78504  -- A ESPERANCA CONDICIONAL DOS ANDARES: constructedLevelExpectations e o TERMO
 78505  --   (todos os campos por prova); expectation_not_imported_contract mede a
 78506  --   distancia ao contrato importado (obstrucao morre exatamente em w(0)=1/2).
 78507  -- Auditoria da gerencia (sessao d554e796): hashes 11/11; recompilacao
 78508  --   independente 8/8 exit 0; axiomas = [propext, Classical.choice, Quot.sound].
 78509  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports da
 78510  --   bancada; nada mais. Namespace ChatgptAudit = procedencia.
 78511  -- NAO move gate; nao e fisica. NOT_FALSIFIED nunca e CONFIRMED.
 78512  -- ---------------------------------------------------------------------
 78513  import TGLExt.TowerExpectation
 78514  
 78515  set_option autoImplicit false
 78516  set_option maxHeartbeats 800000
 78517  namespace ChatgptAudit
 78518  open TGLExt
 78519  noncomputable section
 78520  variable {P : SiteProfile}
 78521  
 78522  def levelRepresent (P : SiteProfile) (N : ℕ) :
 78523      levelSpace P N →ₗ[ℂ] (TowerHilbert P →L[ℂ] TowerHilbert P) where
 78524    toFun := fun v => towerPi P (levelDecode P N v)
 78525    map_add' := by
 78526      intro v w
 78527      apply factor_eq_of_omega (towerPi_mem_factor _)
 78528        ((theFactorObject P).add_mem (towerPi_mem_factor _) (towerPi_mem_factor _))
 78529      simp only [add_apply, towerPi_omega]
 78530      change levelEmbedding P N (levelDecode P N (v+w)) =
 78531        levelEmbedding P N (levelDecode P N v) + levelEmbedding P N (levelDecode P N w)
 78532      simp only [levelDecode_embedding, Submodule.coe_add]
 78533    map_smul' := by
 78534      intro c v
 78535      apply factor_eq_of_omega (towerPi_mem_factor _)
 78536        ((theFactorObject P).smul_mem (towerPi_mem_factor _) c)
 78537      simp only [smul_apply, towerPi_omega]
 78538      change levelEmbedding P N (levelDecode P N (c • v)) =
 78539        c • levelEmbedding P N (levelDecode P N v)
 78540      simp only [levelDecode_embedding, Submodule.coe_smul]
 78541  
 78542  def expectationCLM (P : SiteProfile) (N : ℕ) :
 78543      (TowerHilbert P →L[ℂ] TowerHilbert P) →L[ℂ] (TowerHilbert P →L[ℂ] TowerHilbert P) where
 78544    toLinearMap := expectationLinear P N
 78545    cont := by
 78546      have heval : Continuous (fun x : TowerHilbert P →L[ℂ] TowerHilbert P => x (hOmega P)) := by
 78547        fun_prop
 78548      exact (levelRepresent P N).continuous_of_finiteDimensional.comp
 78549        ((levelSpace P N).orthogonalProjectionOnto.continuous.comp heval)
 78550  
 78551  theorem expectation_bounded (N : ℕ) (x : TowerHilbert P →L[ℂ] TowerHilbert P) :
 78552      ‖towerExpectation P N x‖ ≤ ‖expectationCLM P N‖ * ‖x‖ :=
 78553    (expectationCLM P N).le_opNorm x
 78554  
 78555  #print axioms expectation_bounded
 78556  end
 78557  end ChatgptAudit
 78558  ''',
 78559      "TGLExt/ExpectationBimodule.lean":
 78560  r'''-- ---------------------------------------------------------------------
 78561  -- PEDRA DA BANCADA CHATGPT — ENTREGA_001 (05/09/2026), transposta em 05/09/2026
 78562  -- A ESPERANCA CONDICIONAL DOS ANDARES: constructedLevelExpectations e o TERMO
 78563  --   (todos os campos por prova); expectation_not_imported_contract mede a
 78564  --   distancia ao contrato importado (obstrucao morre exatamente em w(0)=1/2).
 78565  -- Auditoria da gerencia (sessao d554e796): hashes 11/11; recompilacao
 78566  --   independente 8/8 exit 0; axiomas = [propext, Classical.choice, Quot.sound].
 78567  -- Transposicao MECANICA: este cabecalho + prefixo TGLExt. nos imports da
 78568  --   bancada; nada mais. Namespace ChatgptAudit = procedencia.
 78569  -- NAO move gate; nao e fisica. NOT_FALSIFIED nunca e CONFIRMED.
 78570  -- ---------------------------------------------------------------------
 78571  import TGLExt.ExpectationProjection
 78572  
 78573  set_option autoImplicit false
 78574  set_option maxHeartbeats 800000
 78575  namespace ChatgptAudit
 78576  open TGLExt UniformSpace
 78577  noncomputable section
 78578  variable {P : SiteProfile}
 78579  
 78580  theorem left_preserves_level {N : ℕ} (a : Matrix (chainIdx N) (chainIdx N) ℂ)
 78581      {v : TowerHilbert P} (hv : v ∈ levelSpace P N) :
 78582      towerPi P a v ∈ levelSpace P N := by
 78583    obtain ⟨b,rfl⟩ := hv
 78584    refine ⟨a*b, ?_⟩
````
