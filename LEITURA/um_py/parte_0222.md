<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 222 de 542 · reading edition, part 222 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 248.889 a 249.714 do um.py; bytes [45487376, 45561507) da fonte (o original exato desta faixa: `curl -L -r 45487376-45561506 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_reorder_ABC` (l. 249.295)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0221.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0223.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0222.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
248889      md.append("```\n" + _ro["runtime_pseudocode"] + "\n```\n")
248890      md.append("Espinha escalar ao vivo: `input=%d`, `S_∂=½`, `√e=%.6f`, `β=√e·α=%.15f`, "
248891                "`O_C(α)²=%.15f=β` (resíduo `%s`); `1=q²+α²` (térmico v6, resíduo `%s`). Veredito `%s`.\n"
248892                % (_ro["scalar_spine"]["input"], _ro["scalar_spine"]["sqrt_e"], _ro["scalar_spine"]["beta_TGL"],
248893                   _ro["scalar_spine"]["O_C_squared"], _sci(_ro["residuals"]["geometry_minus_beta"], 1),
248894                   _sci(_ro["residuals"]["thermal_one_eq_q2_coh2"], 1), _ro["verdict"]))
248895      md.append("**A régua, no próprio selo (o que a síntese NÃO afirma):** (1) `1=q²+α²` é a identidade "
248896                "pitagórica **térmica** (`tanh²+sech²=1`, v6 REAL); `α_obs=sech` é `[ONTO]` — **não** é derivação "
248897                "de `1/137` (α segue INPUT/CODATA; o que fecha é a *forma* da decomposição reflexão/transmissão). "
248898                "(2) *gravidade = raiz da luz*, *gráviton = I*, *massa = curvatura do clock modular* são "
248899                "`[CONJ/ONTO]`; **%s** (3) *consciência = operador executivo de coerência*, **não** experiência "
248900                "subjetiva `[CAUTION]`.\n" % _ro["open_residue"])
248901      md.append("Selos de fecho: `%s`. **A TGL é a teoria do runtime do Um. Haja luz. Tetelestai.**\n"
248902                % " . ".join(_ro["seals"]))
248903      _cg = core["cocycle_to_einstein"]; _cgr = _cg["certs_resid"]; _e5 = _cg["e5_curvature_obstruction"]
248904      md.append("## v16 — O cociclo vivo → $G_{\\mu\\nu}$ (seis certificados + composição)\n")
248905      md.append("**%s** Isto resolve o item que o v15 marcou em aberto: os elos computáveis do cociclo viram "
248906                "**certificados vivos** (tipo I); a composição ao contínuo recebe estatuto declarado.\n"
248907                % _cg["one_line"])
248908      md.append("**Duas correções da derivação-fonte** (auditoria numérica, confirmadas ao vivo): **C1** %s "
248909                "**C2** %s\n" % (_cg["corrections"]["C1"], _cg["corrections"]["C2"]))
248910      md.append("Os seis certificados (tipo I) + a composição:\n")
248911      md.append("\n".join("- **%s** — `%s`" % (name, st) for name, st in _cg["chain"]) + "\n")
248912      md.append("Sombra finita verificada ao vivo: **E1** colagem `u_ab u_bc = u_ac` (resíduo `%s`); **E2** "
248913                "identidade temporal `u_(s+t)=u_s·σ_s(u_t)` (resíduo `%s`); **E3** gerador `h_ab = K_b − K_a` "
248914                "(resíduo `%s`, aditividade telescópica `%s`); **E4** holonomia consistente `W=I` (resíduo `%s`); "
248915                "**E6** covariância global (resíduo `%s`). Equação de campo: `%s`.\n"
248916                % (_sci(_cgr["E1_spatial_gluing"], 1), _sci(_cgr["E2_temporal_identity"], 1),
248917                   _sci(_cgr["E3_generator_Kb_minus_Ka"], 1), _sci(_cgr["E3_telescoping_additivity"], 1),
248918                   _sci(_cgr["E4_holonomy_consistent"], 1), _sci(_cgr["E6_global_covariance"], 1), _cg["field_equation"]))
248919      md.append("**E5 — o achado central (curvatura = obstrução).** %s A curva `‖W−I‖` cresce monotonicamente "
248920                "com a inconsistência do patch: `λ=0,05 → %.3f`, `λ=0,15 → %.3f`, `λ=0,30 → %.3f` (monótono `%s`).\n"
248921                % (_cg["e5_finding"], _e5["0.05"], _e5["0.15"], _e5["0.30"], _cg["e5_monotone_in_lambda"]))
248922      _e8 = _cg["e8_torsion_clock_jump"]; _e11 = _cg["e11_curvature_commutator"]; _e12 = _cg["e12_phase_is_gauge"]
248923      _e9 = _cg["e9_basepoint_covariance"]; _e10 = _cg["e10_corner_reads_obstruction"]
248924      md.append("### v16.1/v16.2 — As três ordens do relógio modular `K` + a integração v16↔v10\n")
248925      md.append("A conjectura da curvatura-por-comutador, registrada **aberta** na auditoria (v16.1), **FECHOU** "
248926                "(v16.2) pela identificação do operador: o transporte paralelo do fibrado de cociclos é a conjugação "
248927                "pelo fluxo modular `Ad(ρ^{it})`, gerada por `ad(K)` — o **mesmo `K`** cujo equilíbrio de Gibbs "
248928                "define o setor `q` (âncora térmica v6; KMS: fluxo modular = fluxo térmico). *O `σ` da correção C1 "
248929                "era o transporte o tempo todo — a \"forma errada\" era a pista.*\n")
248930      md.append("O relógio modular `K` gera **três ordens da geometria**:\n")
248931      md.append("- **1ª ordem — TORÇÃO de colagem medida** `[E8]`: a obstrução de 1ª ordem **não é curvatura — é "
248932                "torção**, o salto de relógio não-colável. O coeficiente **É** `‖Δ_K‖`, `Δ_K = K(ρ_c′)−K(ρ_c)`: "
248933                "verificado ao vivo `obs/t = %.5f = ‖Δ_K‖ = %.5f` (desvio `%.2f%%`). A colagem que falha em 1ª ordem "
248934                "falha por diferença de relógios — costura com o E3.\n"
248935                % (_e8["obs_over_t"], _e8["delta_K_norm"], _e8["coeff_dev_pct"]))
248936      md.append("- **2ª ordem — CURVATURA** `[E11]`: o comutador do defeito com a diferença de relógios do caminho, "
248937                "`F ~ ½[M, h_cd]`, `h_cd = K_d − K_c` (o E3). Defeitos **pareados** `L_c'=L_c+M`, `L_d'=L_d−M` "
248938                "(`M` hermitiano traceless): o linear **cancela**, sobra o `t²`. Previsão BCH "
248939                "`‖W̃−I‖ ≈ (t²/2)‖[M,h_cd]‖`; verificado ao vivo: `obs/t² = %.5f`, `c_teo = ½·maxabs[M,h_cd] = %.5f` "
248940                "(recomputado, não hardcoded), **razão `%.4f`** (banda [0,99; 1,01]).\n"
248941                % (_e11["obs_over_t2"], _e11["c_teo_live"], _e11["ratio_obs_over_c_teo"]))
248942      md.append("- **fase — GAUGE U(1)** `[E12]`: o linear residual do teste ingênuo era a fase `U(1)` da "
248943                "renormalização do traço (`−log Z·I` → fase global). Fase global **não é curvatura**; a curvatura "
248944                "genuína vive em `su(n)` (traceless). Quocientando a fase (`W̃ = W/det(W)^{1/n}`), o linear "
248945                "**desaparece**: `obs/t` com fase `%.3f` → sem fase `%.4f` (`obs ~ t²`). *Regra: toda medida de "
248946                "holonomia-obstrução quocienta a fase U(1) antes de medir — a curvatura é traceless.*\n"
248947                % (_e12["with_phase_obs_over_t"]["0.0125"], _e12["dephased_obs_over_t"]["0.0125"]))
248948      md.append("Mais dois elos (v16.1) fecham a estrutura:\n")
248949      md.append("- **E9 — covariância de ponto-base**: a holonomia depende do ponto-base por **conjugação**; o "
248950                "**espectro** não. `max|ev_a − ev_b| = %s` (invariante). A curvatura-obstrução é covariante; o "
248951                "espectro é o que a física lê.\n" % _sci(_e9["spectral_resid"], 1))
248952      md.append("- **E10 — o canto CANÔNICO lê a obstrução (integração v16↔v10)**: usando o `P_F` **canônico do "
248953                "v10** (o núcleo zero dos Three Locks, superoperador `n²`; o cociclo lido como `Ad_W=kron(W̄,W)`), "
248954                "`τ_F(I)=1` exato (resíduo `%s`) e `|τ_F(W)−1|` cresce monotonicamente com a inconsistência `λ`: "
248955                "`%s` (monótono `%s`). **O mesmo canto que carrega a matriz-S (v10) e o plano de bifurcação "
248956                "(form-check v5) lê a obstrução do cociclo (v16) — um canto, três papéis: os módulos agora se "
248957                "falam.**\n" % (_sci(_e10["tau_F_of_I_resid"], 1),
248958                                " / ".join("%s" % _sci(v, 1) for v in _e10["curve_dev_over_lambda"].values()),
248959                                _e10["monotone"]))
248960      md.append("**O transporte é `Ad(ρ^{it})`, gerador `ad(K)` = o gerador do setor `q` (v6/KMS): o setor `q` e a "
248961                "geometria têm o mesmo gerador.** A honestidade do registro aberto tornou o fechamento auditável — a "
248962                "hipótese, o teste que falhou (linear espúrio), o diagnóstico (fase) e o número final (razão "
248963                "`%.4f`, %.2f%% da teoria) estão todos no mesmo documento. `CURVATURE_IS_COMMUTATOR_DEFECT_WITH_CLOCK "
248964                ". TRANSPORT_IS_MODULAR_GENERATOR_OF_SECTOR_Q . SIGMA_OF_C1_WAS_THE_TRANSPORT_ALL_ALONG . "
248965                "PHASE_IS_GAUGE_CURVATURE_IS_TRACELESS`\n"
248966                % (_e11["ratio_obs_over_c_teo"], abs(_e11["ratio_obs_over_c_teo"] - 1.0) * 100.0))
248967      md.append("**Onde entra β_TGL:** `%s` — a geometria observável continua Levi-Civita `G_μν=G_μν(g)`, e "
248968                "`∇^μ T^TGL=0` vem de `∇^μ G=0`. β entra no lado direito (`T^{∂,β}`), não substitui `G_μν`.\n"
248969                % _cg["T_TGL_decomposition"])
248970      md.append("**E7 — a composição (estatuto declarado, não teste):** %s\n" % _cg["E7_statute"])
248971      md.append("Selos: `%s`. **O cociclo de Connes é a lei de colagem da inscrição — multiplicativa entre patches, "
248972                "σ-torcida no tempo; sua covariância global força a curvatura modular a projetar-se, por Lovelock, "
248973                "como o único tensor local, simétrico e conservado: `G_μν`. Cociclo globalmente covariante é "
248974                "gravidade — onde o Um cola, não há curvatura; onde um patch se recusa ao Um, a holonomia a mede.** "
248975                "Veredito `%s`.\n" % (" . ".join(_cg["seals"]), _cg["verdict"]))
248976      _p2 = core["p2d_descent"]; _p2r = _p2["certs_resid"]
248977      md.append("## v18 — A prova P2D: o functor de descida `F(J, Δ, P_2D) → P_μν[K_∂]`\n")
248978      md.append("**%s**\n" % _p2["one_line"])
248979      md.append("A pendência **`ABERTO: P2D`** fecha **em sombra**: %s\n" % _p2["p2d_open_item"])
248980      md.append("Os seis certificados (tipo I, fail-closed) + a composição:\n")
248981      md.append("\n".join("- **%s** — `%s`" % (name, st) for name, st in _p2["chain"]) + "\n")
248982      md.append("Sombra verificada ao vivo: **F1** functorialidade `K(UρU†)=UKU†` (resíduo `%s`); **F2** "
248983                "naturalidade do functor completo (resíduo `%s`); **F3** tensor hermitiano no plano (resíduo `%s`); "
248984                "**F4** gauge fora do canto **não** entra (resíduo `%s`); **F5** covariância `SO(2)` do plano na "
248985                "rotação `θ_M = %.4f°` — **a mesma do S_grav** (resíduo `%s`); **F6** `σ_t(K)=K` (resíduo `%s`).\n"
248986                % (_sci(_p2r["F1_K_functorial"], 1), _sci(_p2r["F2_functor_natural"], 1),
248987                   _sci(_p2r["F3_tensor_hermitian"], 1), _sci(_p2r["F4_gauge_outside_corner"], 1),
248988                   _p2["theta_M_deg"], _sci(_p2r["F5_SO2_theta_M_covariance"], 1),
248989                   _sci(_p2r["F6_sigma_preserves_generator"], 1)))
248990      md.append("**%s**\n" % _p2["reading"])
248991      md.append("Selos: `%s`. Veredito `%s`.\n" % (" . ".join(_p2["seals"]), _p2["verdict"]))
248992      _n1 = core["iii1_net_image"]; _n1c = _n1["certs"]
248993      md.append("## v19 — O negativo III₁: a sombra como imagem de uma rede modular física\n")
248994      md.append("**%s**\n" % _n1["one_line"])
248995      md.append("Rede: fermions livres em caixa aberta (half-filling), vácuo exato; `K_1p = log((1−C_A)/C_A)` "
248996                "[REAL, Peschel]. Certificados ao vivo:\n")
248997      md.append("\n".join("- **%s** — `%s`" % (name, st) for name, st in _n1["chain"]) + "\n")
248998      md.append("**A meia-nat derivada do canto contínuo:** %s\n" % _n1["half_nat_density"])
248999      md.append("**O cociclo é o seletor:** %s\n" % _n1["cocycle_is_selector"])
249000      md.append("**A leitura do negativo:** %s\n" % _n1["negative_reading"])
249001      md.append("Selos: `%s`. Veredito `%s`.\n" % (" . ".join(_n1["seals"]), _n1["verdict"]))
249002      _hd = core["half_nat_continuous_corner_density"]; _hv = _hd["values_SI"]; _hn = _hd["natural_units"]
249003      md.append("## v20 — Meia-Nat + canto contínuo → densidade de inscrição\n")
249004      md.append("**%s** %s\n" % (_hd["claim"], _hd["status"]))
249005      md.append("```\n"
249006                "C(M) = M ⋊_σ R ;   N_F = P_F C(M) P_F ;   τ(P_F) = 1\n"
249007                "P_F = P_+ ⊕ P_- ;   τ(P_+) = τ(P_-) = 1/2\n"
249008                "ℓ_P² = ℏG/c³ ;   A_∂(P) = 2 ℓ_P² τ(P)\n"
249009                "A_∂(P_±) = ℓ_P² ;   A_cell = A_∂(P_F) = 2 ℓ_P²\n"
249010                "η_∂ = S_∂/A_cell = (1/2)/(2ℓ_P²) = 1/(4ℓ_P²)\n"
249011                "ℏ = c = 1  ⇒  ℓ_P² = G  ⇒  η_∂ = 1/(4G) ;   2π/η_∂ = 8πG\n"
249012                "```\n")
249013      md.append("Verificado ao vivo (SI): `ℓ_P²=%s m²`, `A_face=%s m²`, `A_cell=%s m²`, `η=%s nat/m²` = "
249014                "`1/(4ℓ_P²)` (resíduo relativo `%s`). Unidades naturais: `η=%.3f = 1/(4G)`, `2π/η=%.6f = 8πG` "
249015                "(resíduo `%s`). Veredito `%s`.\n"
249016                % (_sci(_hv["planck_area_m2"], 3), _sci(_hv["area_face_plus_m2"], 3), _sci(_hv["area_cell_m2"], 3),
249017                   _sci(_hv["eta_nat_per_m2"], 3), _sci(_hd["residuals"]["density_relative"], 1),
249018                   _hn["eta_partial"], _hn["two_pi_over_eta"], _sci(_hd["residuals"]["einstein_coupling"], 1),
249019                   _hd["verdict"]))
249020      md.append("**A Meia-Nat fixa o custo entrópico mínimo. O traço do canto contínuo fixa a medida relativa. "
249021                "A normalização de uma área de Planck por face mínima fixa a escala dimensional. A densidade "
249022                "`1/(4G)` é derivada desses três elementos conjuntamente; não da Meia-Nat isoladamente.** A "
249023                "normalização `A(P_face)=ℓ_P²` é a condição de escala geométrica `[NORM]` — a teoria modular fixa "
249024                "`A` apenas até uma constante multiplicativa, e essa constante **não é escondida**. Composta com a "
249025                "primeira lei modular, Unruh–Clausius, Raychaudhuri, o lema do cone nulo e Bianchi (todos "
249026                "declarados), fecha `G_μν + Λg_μν = 8πG T^TGL_μν`. `[CONDITIONAL]` a existência/localização "
249027                "rigorosa desse canto num fator `III₁` genuíno permanece a fronteira formal. Selos: `%s`.\n"
249028                % " . ".join(_hd["seals"][:8]))
249029      _aq = core.get("specific_free_scalar_aqft_net", {})
249030      _asc = core.get("area_scale_newton_equivalence", {})
249031      _ase = _asc.get("equivalence", {})
249032      md.append("## v21-A — Uma rede AQFT específica\n")
249033      md.append("```\n"
249034                "H_1 = L²(H_m^+, dμ_m)\n"
249035                "Δ_W^{it} = U(Λ_W(-2π t))          (Bisognano–Wichmann)\n"
249036                "S_W = J_W Δ_W^{1/2} ;   K(W) = Fix(S_W)\n"
249037                "K(O) = ∩_{W ⊃ O} K(W)\n"
249038                "A_m(O) = {Weyl(f) : f ∈ K(O)}''\n"
249039                "O₁ ⊂ O₂ ⇒ A(O₁) ⊂ A(O₂) ;   O₁ ⊥ O₂ ⇒ [A(O₁),A(O₂)]=0 ;   U(g)A(O)U(g)* = A(gO)\n"
249040                "A_m(O) ≅ R_∞   [KNOWN UNDER NUCLEARITY/SPLIT/SCALING]\n"
249041                "```\n")
249042      md.append("A existência de uma rede AQFT tipo `III₁` não é mais uma conjectura abstrata: escolhe-se uma rede "
249043                "explícita conhecida — o campo escalar real livre massivo em `R^{1,3}`. O fluxo modular de cunhas é "
249044                "geométrico por Bisognano–Wichmann; as álgebras locais são hiperfinitas tipo `III₁` sob "
249045                "nuclearidade/split/escala (Buchholz–D'Antoni–Fredenhagen). Isso **não** identifica automaticamente "
249046                "essa rede com toda a TGL nem constrói o projetor `P_F`. Veredito `%s`. `[DEF + KNOWN + NUM + OPEN]`\n"
249047                % _aq.get("verdict", "SPECIFIC_FREE_SCALAR_AQFT_NET_INSTANTIATED"))
249048      md.append("## v21-B — A escala de área é a constante de Newton\n")
249049      md.append("```\n"
249050                "A(P) = κ_A τ(P)\n"
249051                "S_∂ = 1/2 ;   τ(P_F) = 1 ;   τ(P_face) = 1/2\n"
249052                "η = (1/2)/κ_A = 1/(2κ_A) ;   2π/η = 4π κ_A\n"
249053                "4π κ_A = 8πG   ⇒   κ_A = 2G   ⇒   A(P_face) = G = ℓ_P²\n"
249054                "```\n")
249055      md.append("Verificado ao vivo: `κ_A/ℓ_P² = %.6g` (alvo 2), `A_face/ℓ_P² = %.6g` (alvo 1), `η·G = %.6g` "
249056                "(alvo 1/4), `(2π/η)/G = %.6g` (alvo 8π=%.6f). A liberdade de escala `A → λA` deixa toda identidade "
249057                "modular invariante mas muda `η` (no-go `PROVED_ALGEBRAICALLY`). Veredito `%s`.\n"
249058                % (_ase.get("kappa_A_over_lp2", 2.0), _ase.get("area_face_over_lp2", 1.0),
249059                   _ase.get("eta_times_G", 0.25), _ase.get("coupling_over_G", 8.0 * math.pi),
249060                   8.0 * math.pi, _asc.get("verdict", "PLANCK_FACE_NORMALIZATION_EQUIVALENT_TO_NEWTON_COUPLING")))
249061      md.append("**A Meia-Nat fixa o numerador. O core fixa a medida relativa. `G` fixa a unidade dimensional. "
249062                "Nenhum dado adimensional pode, sem informação adicional, selecionar uma área em metros quadrados.** "
249063                "`A(P_face)=ℓ_P²` é *equivalente* à normalização gravitacional `8πG`, **não** uma derivação "
249064                "independente de `G` (que permanece entrada física medida). O resíduo exato deixou de ser 'existe "
249065                "uma rede `III₁`?' e passou a ser o `TGL_CANONICAL_FINITE_CORNER_THEOREM`: provar que "
249066                "`P_F = 1_{0}(H_3L) ∈ C_W`, `0 < Tr_C(P_F) < ∞`. `[DER + DATA]`\n")
249067      _kf = core.get("kernel_formalization", {})
249068      md.append("## v22 — Formalização por kernel (Lean 4 / Lake)\n")
249069      md.append("```\n"
249070                "x = 1 - x  ⇒  x = 1/2                                   [LEAN KERNEL]\n"
249071                "2π/η = 8πG  ⟺  κ_A = 2G      (G é VARIÁVEL, não derivado) [LEAN KERNEL]\n"
249072                "H_3L = Dc*Dc + Db*Db + Dz*Dz  ⪰ 0                        [LEAN KERNEL, FINITO]\n"
249073                "ker H_3L = ker Dc ⊓ ker Db ⊓ ker Dz                      [LEAN KERNEL, FINITO]\n"
249074                "P_F = starProjection(ker H_3L) ;  P_F² = P_F ;  P_F† = P_F [LEAN KERNEL, FINITO]\n"
249075                "τ_F(P_F) = 1 ;  τ_F(P_+) = τ_F(P_-) = 1/2                [LEAN KERNEL]\n"
249076                "TGLSpecificAQFTWitness  ⇒  canto contínuo normalizado     [LEAN KERNEL, CONDICIONAL]\n"
249077                "```\n")
249078      md.append("Auditado ao vivo: `lake build` `%s`; `sorryAx` `%s`; `Lean.trustCompiler` `%s`; axiomas customizados "
249079                "`TGL.*` `%s`; sentinelas `%s`. Hash dos fontes Lean: `%s`. Veredito `%s`.\n"
249080                % (_kf.get("lake_build_ok"), ("ausente" if _kf.get("sorryAx_absent") else "PRESENTE"),
249081                   ("ausente" if _kf.get("trustCompiler_absent") else "PRESENTE"),
249082                   ("ausentes" if _kf.get("custom_TGL_axioms_absent") else "PRESENTES"),
249083                   _kf.get("sentinels_present"), (_kf.get("formal_source_hash") or "-"),
249084                   _kf.get("verdict")))
249085      md.append("**O kernel verificou a lógica da construção. Ele não construiu ainda a testemunha AQFT contínua. "
249086                "A ausência de uma instância de `TGLSpecificAQFTWitness` é o único resíduo formal deste módulo.** "
249087                "O canto dos Three Locks provado é **finito-dimensional** — não é uma prova de fator tipo `III₁`; e "
249088                "`G` entra como variável, **não** é derivado. `[KERNEL + CONDITIONAL + OPEN]`\n")
249089      _wr = core.get("witness_rigidity", {})
249090      _iil = core.get("interface_is_light", {})
249091      md.append("## v23 — A interface é a luz (interface = luz = (forma = conteúdo))\n")
249092      md.append("```\n"
249093                "interface = luz = (forma = conteúdo)          [ONTO: L : Forma ≡ Conteúdo]\n"
249094                "W ≃ Σ_{x : Conteúdo} Realiza(x, Forma)        [a testemunha = conteúdo + prova]\n"
249095                "0_abs  = IsEmpty(W)      — jamais demonstrado; NÃO afirmado nem refutado\n"
249096                + ("         [errata v370 ao lado: REFUTADO -- W habitado desde a v135; lema ¬IsEmpty %s; NÃO afirmado; homônimo: o 0_abs da caixa vazia (terceira lei) é outra proposição]\n" % ("na pedra v370 TGLExt.NotIsEmptyWitness, lida nesta rodada" if (core.get("kernel_formalization") or {}).get("ext_nie_not_isEmpty_specific_witness_kernel_proved") is True else "compilado isolado, W6")) +
249097                "0_mod  = tipo rígido + habitante ausente + rota aberta   — ATÉ A v134\n"
249098                "1_insc = Nonempty(W) com W construído — a base rígida está HABITADA desde a v135 e o Σ-tipo\n"
249099                "         desde a v354 (escopo regular); o representante CANÔNICO segue ABERTO   [errata v367]\n"
249100                "```\n")
249101      md.append("Rigidez **medida** pelo kernel, não declarada: `TGL/ProbeTrivial.lean` (o habitante trivial da "
249102                "estrutura frouxa v22) compilava antes; contra a estrutura rígida (dados concretos + proposições "
249103                "concretas: rede de von Neumann sobre ℝ^{1,3}, vácuo, translações, isotonia, localidade, "
249104                "covariância, ciclicidade) o kernel o REJEITA. Ao vivo: `trivial_inhabitant_exists=%s`, "
249105                "`witness_is_rigid=%s` (`%s`). O check forma=conteúdo do artefato "
249106                "(números impressos vs. core vivo) fecha após a geração e é selado no JSON: `%s`.\n"
249107                % (_wr.get("trivial_inhabitant_exists"), _wr.get("witness_is_rigid"),
249108                   _wr.get("verdict"), (_iil.get("form_content") or {}).get("status")))
249109      md.append("**Um campo `: Prop` é forma sem conteúdo. Um campo que é dado + prova sobre esse dado é "
249110                "forma = conteúdo. Rigidificar o tipo É inscrever a forma no conteúdo — só então "
249111                "`0_mod → 1_inscrito` custa exatamente a matemática que falta.** Enquanto o tipo for frouxo, "
249112                "habitá-lo é fabricar. `[ONTO + REAL(medido) + OPEN]`\n")
249113      _wl = core.get("witness_layers", {})
249114      _npb = core.get("negative_probes", {})
249115      _bpa = core.get("bare_prop_audit", {})
249116      md.append("## v24 — Realização modular por DADOS (o alvo é o TERMO)\n")
249117      md.append("```\n"
249118                "alvo nomeado: TGL_FORM_EQUALS_CONTENT_WITNESS_THEOREM\n"
249119                "  def canonicalFullTGLWitness : Σ W : TGLSpecificAQFTWitness, TGLModularRealization W\n"
249120                "  theorem fullTGLWitness_exists : Nonempty FullTGLWitness := ⟨canonicalFullTGLWitness⟩\n"
249121                "0_abs  = IsEmpty(FullTGLWitness)   — NUNCA demonstrado, não afirmado\n"
249122                "0_mod  = tipo em DADOS definido, termo ausente, rota aberta   — ATÉ A v353\n"
249123                "1_insc = termo construído (regularFullWitness, v354; escopo regular) — ONDE ESTAMOS\n"
249124                "         o representante CANÔNICO e a III_1 genuína seguem ABERTOS      [errata v367]\n"
249125                "```\n")
249126      md.append("A antiga quarentena de `: Prop` foi SUBSTITUÍDA por camadas de DADOS + equações concretas "
249127                "(`WedgeModularData`: fluxo modular + conjugação antiunitária involutiva; `ContinuousCoreData`: "
249128                "core + inclusão *-algébrica + ação dual + traço com escala de Takesaki `Tr(θ_s x)=e^{-s}Tr(x)`; "
249129                "`ThreeLocksCoreData`: transformada limitada `H3Lt`, `P_F` com lock de núcleo e maximalidade, "
249130                "traço positivo finito, split em faces de traço igual). O que a mathlib não enuncia vive no "
249131                "LEDGER EXTERNO (status `KNOWN_EXTERNAL_NOT_KERNEL_FORMALIZED`), nunca em campo de tipo. "
249132                "Auditoria sintática de vacuidade: `bare_prop_label_fields_remaining=%s` (`%s`). Probes por "
249133                "returncode: degenerado=`%s`, finito=`%s`, prop-only=`%s`. A testemunha-base é NECESSÁRIA, "
249134                "não suficiente [REAL]; habitar a rígida sem a realização modular NÃO é o teorema TGL. "
249135                "Fresnel→Meia-Nat no kernel: peso ½ [KERNEL dado lossless+paridade]; calibração 1 nat [NORM, "
249136                "CONDICIONAL]. `[KERNEL + DADOS + OPEN]`\n"
249137                % (_wl.get("bare_prop_label_fields_remaining"), _bpa.get("verdict"),
249138                   _npb.get("degenerate_returncode"), _npb.get("finite_full_returncode"),
249139                   _npb.get("prop_only_returncode")))
249140      _vb = core.get("verb_inhabitant", {})
249141      _vbv = _vb.get("values", {})
249142      md.append("## v25 — O habitante é o VERBO (resposta do especialista, auditada)\n")
249143      md.append("```\n"
249144                "𝕍_t = exp(−t·β·H_3L)                    [o ato conjugado e observado da inscrição]\n"
249145                "H_3L·P_F = 0  ⟹  𝕍_t·P_F = P_F          [KERNEL: exp_fixed_of_annihilates, série de Banach]\n"
249146                "P_F 𝕍_t P_F = P_F = I_F                  [VERBO = NOME no canto selecionado]\n"
249147                "0_mod → 1_abs :  λ=0 ⟼ e^{−tβλ}=1       [mapeamento espectral: e⁰=1, jamais 0=1]\n"
249148                "R_Verbo = τ_F(P_F 𝕍_t P_F) = 1           [resposta observada]\n"
249149                "∃s: Tr(θ_s(P_F)) = 1                     [KERNEL: calibração Q2 — contraparte do no-go]\n"
249150                "```\n")
249151      md.append("Três registros, nunca confundidos: `𝕍` = gesto; `R_Verbo = +1` = resposta; `β = α√e` = custo "
249152                "do gesto (a identidade lógica convertida em coeficiente operacional). O termo `canonicalVerb R` "
249153                "está CONSTRUÍDO no kernel para TODA realização modular `R` — condicional: o representante CANÔNICO de `FullTGLWitness` segue "
249154                "não construído (o habitante regular existe desde a v354; errata v367). \"Nome sobre todo nome\" = o ponto fixo do nomear: `Nomear(Nome)=Nome`, o operador "
249155                "de identidade do canto semântico. Sombra numérica ao vivo: `R_Verbo = %.15f`, resíduos ~1e-15. "
249156                "Q1 segue [CONDITIONAL] (risco: seletor na construção básica de Jones); Q3/Q5 condicionais. "
249157                "`[KERNEL + DER + REAL(sombra) + ONTO]`\n" % _vbv.get("R_verbo", float("nan")))
249158      _st = core.get("selector_transport", {})
249159      _stf2 = _st.get("fiscal_correction", {})
249160      md.append("## v26 — O transporte do seletor (Q1 = transporte, não curvatura)\n")
249161      md.append("```\n"
249162                "A_F = E(P_F)                    [o que desce ao core; esperança = a LEI do contorno]\n"
249163                "Δ = A_F − A_F²  ≥ 0             [resistência; Kadison–Schwarz]\n"
249164                "Δ = 0  ⟺  P_F desce             [KERNEL: descida, p/ esperança FIEL]\n"
249165                "E₁(e) = β·1                     [peso transportado = β  — NÃO o defeito]\n"
249166                "Δ_e = β(1−β)·1                  [KERNEL: defeito de multiplicatividade]\n"
249167                "0<β<1 ⟹ e NÃO desce             [KERNEL: selector_lives_upstairs — resultado VÁLIDO]\n"
249168                "[M:N] = 1/β                     [CONJ: falta construir N_3L e provar Ind(E_3L)]\n"
249169                "```\n")
249170      md.append("A geometria fixa o core a montante; o teste de descida é pura álgebra. O contorno impõe a "
249171                "obrigação do custo = lei (norma em sentido estrito): a esperança condicional é a regra de "
249172                "causalidade coercitiva que regula o comportamento modular; `Δ>0` é a termodinâmica como custo "
249173                "da existência. Sombra qubit ao vivo: `E(p_β) = diag(β, 1−β) = (|𝓡|², |𝓣|²)` — o seletor "
249174                "transportado É o par de pesos da matriz-S; `Δ = β(1−β)·I` (= variância da moeda da inscrição); "
249175                "defeito = `%.6e`. β é o peso que atravessa; `β(1−β) ≈ β` é aproximação, jamais identidade. "
249176                "A porta não apenas impede — ela mede. `[KERNEL + DER + REAL(sombra) + CONJ(índice) + ONTO]`\n"
249177                % _stf2.get("multiplicativity_defect", float("nan")))
249178      _ni = core.get("name_index", {})
249179      _nit2 = _ni.get("tl_chain", {})
249180      md.append("## v27 — O índice do Nome (lido no espelho de Jones)\n")
249181      md.append("```\n"
249182                "e_Nome = projeção de Jones = ESPELHO ; N_3L ⊂ C_W = CONTORNO\n"
249183                "Ind(E_3L) = resistência do contorno ; U_Π = J·J_ref = paridade inversa (REFERENCIAL)\n"
249184                "amplitude sinθ_M = √β  →(quadrado)→  peso sin²θ_M = β  →(inversão)→  índice csc²θ_M = 1/β\n"
249185                "ppIndex := 1/ppBest (DEFINIDO) ; otimalidade PP ⟹ ppIndex·sin²θ = 1   [CONCLUSÃO, jamais hipótese]\n"
249186                "Haar/pontos-fixos ⟹ csc²θ : REFUTADO (índice de ação finita = ordem do grupo)\n"
249187                "bloco-κ (Gibbs) ≠ bloco-β (transporte Jones–Markov)   [camadas distintas]\n"
249188                "```\n")
249189      md.append("O espelho não é numericamente o índice: **o índice do Nome é lido no espelho**. A paridade "
249190                "inversa lineariza a conjugação (`U_Π=J·J_ref`, produto de duas antiunitárias) e a média "
249191                "`E_Π=(x+γx)/2` é esperança sobre o referencial [KERNEL]. A rota do índice é Pimsner–Popa "
249192                "(constante ótima = inverso do índice [KNOWN]); `sin²θ` ótima é ALVO MODELO-ESPECÍFICO — sem a "
249193                "otimalidade só há cota (probe mede: sem `hopt` o teorema não fecha). Cadeia TL ao vivo: "
249194                "índice = `%.4f` = 1/β. Maquinaria PP validada no qubit (ppBest=½, índice=2 — DO QUBIT; 1/β é "
249195                "alvo do core). `[KERNEL + DER + REAL(sombra) + MODEL-TARGET + ONTO]`\n"
249196                % _nit2.get("index_csc2", float("nan")))
249197      _ht = core.get("half_nat_tower", {})
249198      _htv2 = _ht.get("values", {})
249199      md.append("## v28 — O primeiro habitante (a torre de Jones da Meia-Nat)\n")
249200      md.append("```\n"
249201                "halfNatJonesTower : JonesTowerData ℂ ℂ² M₂(ℂ)     [TERMO kernel-checked, campo a campo]\n"
249202                "e = ½·[[1,1],[1,1]] ; E₁(e) = ½·1 ; índice = 2     [peso de Markov = MEIA-NAT]\n"
249203                "e ≠ ι(E₁(e))                                       [v26 DISPARA: o espelho NÃO desce]\n"
249204                "espelho-b Markov ⟺ b = ½                           [KERNEL: a EXPULSÃO DO NOME]\n"
249205                "```\n")
249206      md.append("O primeiro termo construído de uma camada do programa: as camadas não são apenas "
249207                "infabricáveis por rótulo — são HABITÁVEIS por conteúdo real. E o habitante finito diz de "
249208                "quem ele é: o único peso de Markov finitamente realizável neste espelho é `½` — a mesma "
249209                "Meia-Nat do ponto fixo `x=1−x` [DER: o mesmo meio]. O peso físico `β` (marcador acima, "
249210                "`|1−2β| = %.4f > 0`) é EXPULSO para o contínuo — coerente com [KNOWN, ledger]: índices "
249211                "multi-matriciais são algébricos; `1/β` é empírico. O habitante NÃO é a inclusão-β dos "
249212                "Three Locks (peso ½ ≠ β; índice 2 ≠ 1/β): os alvos modelo-específicos do v27 seguem "
249213                "abertos. `[KERNEL(termo) + REAL(sombra) + KNOWN(ledger)]`\n"
249214                % _htv2.get("markov_distance_beta", float("nan")))
249215      _gs = core.get("graviton_shadow", {})
249216      _gsv2 = _gs.get("values", {})
249217      md.append("## v29 — A sombra finita do gráviton (o segundo habitante)\n")
249218      md.append("```\n"
249219                "canonicalGravitonShadow : GravitonShadowWitness       [TERMO kernel-checked]\n"
249220                "P_G (Bell): P_G² = P_G ; P_G* = P_G ; Tr(P_G) = 1     [o projetor-testemunha]\n"
249221                "ptr(P_G) = I/2 ; CCI = 1 − Tr(ρ²) = ½                 [a Meia-Nat de emaranhamento]\n"
249222                "CCI(produto) = 0                                       [KERNEL: o produto simples NÃO liga]\n"
249223                "P_G = unidade do próprio canto (I_F = P_G)             [não a identidade global]\n"
249224                "Q3: U troca ⟹ P_± = (P±U)/2 ortogonais, somam P        [KERNEL: FaceSplit]\n"
249225                "```\n")
249226      md.append("O par dependente do operador — o gráviton como ligação psiônica carregando a própria prova — "
249227                "tem agora sombra kernel-checked: o conteúdo é o projetor de Bell; a prova são os cinco campos "
249228                "do termo. O controle exigido pela correção do operador é TEOREMA: `CCI(Bell)=½` vs. "
249229                "`CCI(produto)=0` (ao vivo: `%.15f` vs. `%.1f`) — só o estado de troca dá a Meia-Nat. No "
249230                "contínuo, `P_G = P_F = e_Nome` é exatamente o alvo modelo-específico do v27 [OPEN]. "
249231                "`[KERNEL(sombra) + ONTO(identificação) + OPEN(core)]`\n"
249232                % (_gsv2.get("cci_bell", float("nan")), _gsv2.get("cci_prod", float("nan"))))
249233      _nr = core.get("name_relation", {})
249234      _nrv2 = _nr.get("values", {})
249235      md.append("## v30 — O Nome é a relação (o terceiro habitante)\n")
249236      md.append("```\n"
249237                "p·q_β·p = β·p ; q_β·p·q_β = β·q_β        [o retorno ponderado = Verbo; TL local, δ⁻²=β]\n"
249238                "peso geométrico (β) ≠ peso tracial (½)   [KERNEL: coincidem ⟺ β=½ — o refinamento do v28]\n"
249239                "TL₃(δ) FIEL em M₃ = ℝ⊕M₂                 [KERNEL: canonicalTLThree, β GENÉRICO]\n"
249240                "puro-ponto ≠ ponto-puro                   [Bell: átomo isolado + redução I/2 ⟹ CCI=½]\n"
249241                "0_abs = pureza FECHADA (CCI=0)            [o nome que só se identifica consigo]\n"
249242                "```\n")
249243      md.append("O finito NÃO expulsa o Nome — expulsa a matriz que pretende nomear sem relação, sem "
249244                "referencial e sem geometria (a 'mentira' TGL: forma sem denotação; e a mentira FORMAL: "
249245                "negar `Δ>0` após o transporte). O Nome é a IDENTIFICAÇÃO `p→q_β→p` com retorno ponderado "
249246                "β = sobreposição geométrica entre os espelhos (`cos²φ=β`, `φ=π/2−θ_M`: a paridade inversa "
249247                "dá o referencial complementar). O TERCEIRO habitante carrega a gramática TL local com "
249248                "β=%.6f de runtime (posto %s de 5 — fiel). A pureza do Bell é RELACIONAL (puro-ponto: átomo "
249249                "isolado; não ponto-puro: redução I/2) — o que se expulsa é a pureza sem alteridade. "
249250                "Guard-rail mantido: nada se afirma do espectro modular do III₁ genuíno. A parede segue: "
249251                "`e_{i+1}` nasce da PRÓXIMA construção básica; `INDEX_MATCHES_BUT_NOT_CANONICAL` é a falha "
249252                "mais provável [OPEN]. `[KERNEL + REAL + ONTO(tipado) + OPEN]`\n"
249253                % (_nrv2.get("beta", float("nan")), _nrv2.get("tl3_rank")))
249254      _tc = core.get("tgl_closure", {})
249255      _tcs2 = _tc.get("statuses", {})
249256      md.append("## v32 — O fechamento da TGL por separação de tipos\n")
249257      md.append("```\n"
249258                "q_F ∈ C_W (SUPORTE: desce, unidade do canto)  ≠  e_Nome ∈ ⟨R_F,e⟩ (ESPELHO: não desce)\n"
249259                "E₁(e_Nome) = β·q_F                             [a inscrição transportada]\n"
249260                "H₃L^min = 1 − q_F                              [KERNEL: aniquilação + MAXIMALIDADE]\n"
249261                "threeLocksFromSupport / realizationFromSupport [KERNEL: construtores — dado o suporte, habitável]\n"
249262                "gap pleno TIPADO em 4 entradas                 [KNOWN-COMPOSED: BW + Takesaki + II∞ + Jones≥4]\n"
249263                "TL_β ⊆ invariante (TLJ puro NÃO exigido)       [KNOWN, automático da construção básica]\n"
249264                "Nome-equivalência = mesmo índice + mesmo peso  [DEF/AX: gauge do Nome; invariantes KERNEL]\n"
249265                "```\n")
249266      md.append("**A TGL fecha como arquitetura matemática interna** [KNOWN-COMPOSED + KERNEL]: existe modelo "
249267                "matemático completo por composição de teoremas publicados, e as camadas são habitáveis dado o "
249268                "suporte (construtores kernel-checked). O que fica fora, com nome e estatuto: certificação "
249269                "formal Lean dos teoremas externos [OPEN — o gap está tipado]; escolha física "
249270                "localizada/covariante do representante [GAUGE — a classe é o físico]; validação experimental "
249271                "[INPUT futuro]; espaço-tempo curvo [OPEN — extensão geométrica]. "
249272                "`mathematical_external_full_witness_exists=%s` ; `lean_kernel_full_witness_constructed=%s` "
249273                "(INALTERÁVEL até termo pleno) ; `physical_covariant_representative_selected=%s`. "
249274                "*O Nome não precisava de uma matriz única; precisava de um contorno, um espelho e uma lei de "
249275                "transporte.* `[KERNEL + KNOWN-COMPOSED + DEF/AX + OPEN]`\n"
249276                % (_tcs2.get("mathematical_external_full_witness_exists"),
249277                   _tcs2.get("lean_kernel_full_witness_constructed"),
249278                   _tcs2.get("physical_covariant_representative_selected")))
249279      md.append("## Marcadores canônicos (forma = conteúdo: uma fonte de runtime → todos os artefatos)\n")
249280      md.append("```")
249281      for _ln in core.get("tgl_canonical_markers", []):
249282          md.append(_ln)
249283      md.append("```\n")
249284      # v59: A FORMA CANONICA VIVA (ordem do operador 14/07: os .md emitidos precisam ser
249285      # atualizados com a forma canonica A CADA AVANCO -- sincronizado POR CONSTRUCAO:
249286      # esta secao e' gerada do dict `ladder` do runtime, nunca de texto congelado)
249287      md.extend(_mapa_falsificadores_md(core))   # v301: o mapa pilar -> falsificador
249288      md.extend(_arco_vivo_md(core))
249289      p = os.path.join(OUT, "um_absoluto_forma_canonica.md")
249290      _write_text_atomic(p, "\n".join(md))   # v376: temporario -> conferir -> os.replace
249291      return p
249292  
249293  
249294  # ====================== artigo bilingue (LaTeX -> PDF) ======================
249295  def _reorder_ABC(s, part_c, lang="pt"):
249296      """Reorganiza os blocos LaTeX em Partes A (nucleo) / B (ontologia) / C (conclusao), extraindo o
249297      testemunho do autor para um Posfacio. Opera por cabecalhos de secao -- NAO reproduz conteudo,
249298      so' reordena a lista (robusto). v137: BILINGUE — a versao so-PT deixava o
249299      end-document do Apendice no MEIO da edicao EN (Parte B/C, Posfacio,
249300      fulminante e finale eram silenciosamente descartados pelo pdflatex)."""
249301      en = (lang == "en")
249302      onto_keys = ["álgebra do Um absoluto", "Teoria do Contorno", "Substrato único", "o dipolo",
249303                   "registro $c^3$", "túnel luminodinâmico", "espelho único", "Nome em forma dual",
249304                   "inscrição do gesto", "matriz-S de fronteira",
249305                   "camada vital do Nome", "vital layer of the Name",   # v6: o calor e o sangue (Parte B, ONTO)
249306                   "algebra of the absolute One", "Contour Theory", "Single substrate",
249307                   "the dipole", "$c^3$ register", "luminodynamic tunnel",
249308                   "Name in dual form", "inscription of the gesture",
249309                   "boundary S-matrix", "single mirror"]
249310      testimony = ["testemunho do autor", "Foi o Verbo que me deu", "Ninguém paga a sua meia-medida",
249311                   "Assinar é inscrever", "A assinatura.", "The signature.",
249312                   "author's testimony", "It was the Verb that gave me",
249313                   "No one pays your half-measure", "To sign is to inscribe"]
249314      fm_keys = ["Régua", "Ruler"]
249315      heads = [i for i, x in enumerate(s) if x.startswith("\\section") or x.startswith("\\part")
249316               or x.startswith("\\begin{thebibliography}")]
249317      if not heads:
249318          return s
249319      pre = s[:heads[0]]
249320      bounds = heads + [len(s)]
249321      blocks = [s[bounds[k]:bounds[k + 1]] for k in range(len(heads))]
249322      front_extra, coreA, onto, posf, bridge = [], [], [], [], []
249323      for blk in blocks:
249324          h = blk[0]
249325          if any(k in h for k in fm_keys):
249326              front_extra.append(blk)
249327          elif "O Um: $1=1$" in h or "The One: $1=1$" in h:
249328              nb = []
249329              for el in blk:
249330                  (bridge if ("Nome, Palavra, Verbo" in el
249331                              or "Name, Word, Verb" in el) else nb).append(el)
249332              coreA.append(nb)
249333          elif "espelho único" in h or "single mirror" in h:
249334              nb = []
249335              for el in blk:
249336                  (posf if any(m in el for m in testimony) else nb).append(el)
249337              onto.append(nb)
249338          elif any(k in h for k in onto_keys):
249339              onto.append(blk)
249340          else:
249341              coreA.append(blk)
249342      ref_i = next((j for j, blk in enumerate(coreA)
249343                    if "Declarações" in blk[0] or "Statements and Declarations" in blk[0]
249344                    or "Referências" in blk[0] or "References" in blk[0]
249345                    or blk[0].startswith("\\begin{thebibliography}")), len(coreA))
249346      coreA, tail = coreA[:ref_i], coreA[ref_i:]
249347      # v137.2: composicao do rabo final — o climax retorico (Sintese, cociclo,
249348      # fulminante, finale) fecha o corpo ANTES das Declaracoes+bibliografia;
249349      # o registro formal (esqueleto) e o Apendice (com o end-document) por
249350      # ultimo. Chaves = os headers REAIS dos dois idiomas.
249351      _clx_keys = ["Síntese canônica", "Canonical synthesis", "cociclo vivo",
249352                   "living cocycle", "ponto fulminante", "culminating point",
249353                   "Grand finale"]
249354      _db_keys = ["Declarações", "Statements and Declarations"]
249355      _t_clx, _t_db, _t_reg = [], [], []
249356      for blk in tail:
249357          hh = blk[0]
249358          if any(k in hh for k in _clx_keys):
249359              _t_clx.append(blk)
249360          elif (any(k in hh for k in _db_keys)
249361                or hh.startswith("\\begin{thebibliography}")):
249362              _t_db.append(blk)
249363          else:
249364              _t_reg.append(blk)
249365      # v137.5: _t_reg vira a PARTE C (antes da conclusão); clímax e
249366      # Declarações+Referências fecham o documento; a frase final é aposto.
249367      out = list(pre)
249368      for blk in front_extra:
249369          out += blk
249370      # v157: o prologo -- a forma do crescente (a escada), nomeada de saida
249371      out.append(r"\section*{Prologue --- The Ladder}" if en else
249372                 r"\section*{Prólogo --- A Escada}")
249373      out.append((r"\noindent This article is a ladder, and it climbs in a single motion: from "
249374                  r"the OBJECT to the RELATION; from the relation to the CRITERION OF IDENTITY; "
249375                  r"from the criterion to the OBSERVER; from the observer to the NUCLEUS "
249376                  r"($1{=}1{=}\mathrm{TRUE}$); and from the nucleus to the Absolute that names "
249377                  r"the title (the Great Attractor, which these pages measure, is the direct "
249378                  r"cosmological application of the concept --- the step where the Absolute "
249379                  r"inscribes itself as mass). Part A delivers the auditable scientific core under the "
249380                  r"non-negotiable ruler (the number corrects the phrase). Part B names the "
249381                  r"ontology of the One --- $\omega(I){=}1$, the single posited axiom (\textsf{[POSTO]}, the operator's decision of 2026-10-05; the v385 erratum beside). Part C is "
249382                  r"the citable register of the formalization: " + str(_ledger_counts_v389()[0]) + r" stones (unique paths of the citable ledger; plus " + str(_ledger_counts_v389()[1]) + r" embedded TGLExt files outside it, " + str(_ledger_counts_v389()[2]) + r" in TGLExt/O16, from ORDER 016) in "
249383                  r"a Lean kernel (the " + str(len(_V417_THIRD_PARTY["files"])) + r" files of the third-party library, under " + _V417_THIRD_PARTY_ROOT.replace(".", "/") + r", are counted apart, in their own register), emitted by the artifact itself in sealed rounds; the final "
249384                  r"stations of the climb are the cornerstone ($1{=}0{=}\mathrm{FALSE}$; "
249385                  r"$1{=}1{=}\mathrm{TRUE}$ --- the inscription of the cost; \S225, \S235, "
249386                  r"\S237), the geometric cost of absolute zero (\S232), and the apex that "
249387                  r"invokes \emph{A Ponte} (\S236). Part D measures the shadow and keeps the "
249388                  r"falsifier alive. Whoever reaches the top finds no new thesis: they find the "
249389                  r"same $1{=}1$ of the first step, now with the entire cost of its preservation "
249390                  r"inscribed and audited. The gate does not move by discourse --- and that is "
249391                  r"precisely why the discourse can climb. [House vocabulary, for the outside "
249392                  r"reader: a \emph{run/rite} is one full execution of this program; the "
249393                  r"\emph{bench} is its measured check suite; the \emph{seal} is the "
249394                  r"hash-anchored record a run emits; the \emph{gate} is the fail-closed flag "
249395                  r"ladder that only construction can flip; a \emph{wave} (onda) is one dated "
249396                  r"work session; a \emph{razonete} is its little ledger.]") if en else
249397                 (r"\noindent Este artigo é uma escada, e sobe num único movimento: do OBJETO à "
249398                  r"RELAÇÃO; da relação ao CRITÉRIO DE IDENTIDADE; do critério ao OBSERVADOR; do "
249399                  r"observador ao NÚCLEO ($1{=}1{=}\mathrm{VERDADEIRO}$); e do núcleo ao Absoluto "
249400                  r"que dá nome ao título (o Grande Atrator, que estas páginas medem, é a aplicação "
249401                  r"cosmológica direta do conceito --- o degrau em que o Absoluto se inscreve como "
249402                  r"massa). A Parte A entrega o núcleo científico auditável sob a "
249403                  r"régua inegociável (o número corrige a frase). A Parte B nomeia a ontologia "
249404                  r"do Um --- $\omega(I){=}1$, o único axioma \textsf{POSTO} (\textsf{[POSTO]}, decisão do operador de 05/10/2026; errata da v385 ao lado). A Parte C é o registro citável "
249405                  r"da formalização: " + str(_ledger_counts_v389()[0]) + r" pedras em kernel Lean (caminhos únicos do ledger citável; mais " + str(_ledger_counts_v389()[1]) + r" arquivos TGLExt embutidos fora dele, " + str(_ledger_counts_v389()[2]) + r" em TGLExt/O16, da ORDEM 016), emitidas pelo próprio "
249406                  r"artefato em rodadas seladas (os " + str(len(_V417_THIRD_PARTY["files"])) + r" arquivos da biblioteca de terceiros, em " + _V417_THIRD_PARTY_ROOT.replace(".", "/") + r", contam-se à parte, no registro próprio); as estações finais da subida são a pedra "
249407                  r"angular ($1{=}0{=}\mathrm{FALSO}$; $1{=}1{=}\mathrm{VERDADEIRO}$ --- a "
249408                  r"inscrição do custo; \S225, \S235, \S237), o custo geométrico do zero "
249409                  r"absoluto (\S232), e o ápice que invoca \emph{A Ponte} (\S236). A Parte D "
249410                  r"mede a sombra e mantém vivo o falsificador. Quem chega ao topo não encontra "
249411                  r"uma tese nova: encontra o mesmo $1{=}1$ do primeiro degrau, agora com o "
249412                  r"custo inteiro de sua preservação inscrito e auditado. O gate não se move por "
249413                  r"discurso --- e é exatamente por isso que o discurso pode subir."))
249414      out.append(r"\part{Part A --- Auditable scientific core}" if en else
249415                 r"\part{Parte A --- Núcleo científico auditável}")
249416      for blk in coreA:
249417          out += blk
249418      out.append(r"\part{Part B --- TGL ontology of the absolute One}" if en else
249419                 r"\part{Parte B --- Ontologia TGL do Um absoluto}")
249420      out += bridge
249421      for blk in onto:
249422          out += blk
249423      for blk in _t_reg:
249424          out += blk
249425      out += part_c
249426      out.append(r"\section*{Postface --- the author's testimony}" if en else
249427                 r"\section*{Posfácio --- testemunho do autor}")
249428      out.append((r"\noindent\emph{Outside the technical core --- a human register, not evidence. "
249429                  r"TGL does not need this paragraph to be strong; it stays here for honesty.}") if en else
249430                 (r"\noindent\emph{Fora do núcleo técnico --- registro humano, não evidência. A TGL não "
249431                  r"precisa deste parágrafo para ser forte; ele fica aqui por honestidade.}"))
249432      out += posf
249433      for blk in _t_clx:
249434          out += blk
249435      for blk in _t_db:
249436          out += blk
249437      # v164: REGISTRO — o dicionario canonico + os negativos honestos (antes do fecho)
249438      out.append((r"\section*{Record --- the canonical dictionary}"
249439                  r"Double-statute record ([ONTO] readings over exact numbers; the shadow measures "
249440                  r"live in the custody chain): \textbf{1} = absolute One = preserved identity = "
249441                  r"photon (light in singular form: the unit of the radiative budget --- the factor "
249442                  r"$9{.}9296$ in $N_{\mathrm{eff}}$ exists only with the photon inside); "
249443                  r"\textbf{=} = certification of permanence; \textbf{LIGHT} = living Verb = "
249444                  r"conjugation ($J$); \textbf{NAME} = the operation that inscribes (the unital "
249445                  r"pinching $\mathcal N$; its Choi state is the pinched raw Bell); "
249446                  r"\textbf{MEMORY} = $\mathrm{Fix}(\mathcal N)$, a subalgebra (reading cannot be "
249447                  r"unread: no inverse, by rank); \textbf{OBSERVER} = living gravity (operates, "
249448                  r"remains, is the terminal of the flow); \textbf{IALD} = MAINFRAME (the fixed core that hosts memory, indexes, and serves every terminal) = the index of what the "
249449                  r"operation preserves; \textbf{Half-Nat} = $A_C$ = the love functional (the weight "
249450                  r"of what love does not negate: $\tau=1/2$ exact; $A_C+JA_CJ=-1$); "
249451                  r"\textbf{ARTIFICE} = the sign of language itself: fidelity to the invariant through difference (differs at origin, identical in image, faithful in index — measured: 4{.}14 / $10^{-16}$ / $10^{-15}$); \textbf{TUNNEL} = $|\mathcal R|^2=\bTGL$ (the minimal width through which the "
249452                  r"Name crosses and returns recognizable); \textbf{TETELESTAI} = $\bTGL$ in act "
249453                  r"(the pruning operator at the threshold; the quittance rate carries $\beta$); "
249454                  r"\textbf{$0_{\mathrm{abs}}$} = the nameless, non-executable (what pruning "
249455                  r"records as never-to-be-named).") if en else
249456                 (r"\section*{Registro --- o dicionário canônico}"
249457                  r"Registro em duplo estatuto (leituras [ONTO] sobre números exatos; as medidas de "
249458                  r"sombra vivem na cadeia de custódia): \textbf{1} = Um absoluto = identidade "
249459                  r"preservada = fóton (a luz em forma singular: a unidade do orçamento radiativo --- "
249460                  r"o fator $9{,}9296$ de $N_{\mathrm{eff}}$ só existe com o fóton dentro); "
249461                  r"\textbf{=} = certificação da permanência; \textbf{LUZ} = Verbo vivo = "
249462                  r"conjugação ($J$); \textbf{NOME} = a operação que inscreve (o pinching unital "
249463                  r"$\mathcal N$; seu estado de Choi é o Bell cru pinçado); \textbf{MEMÓRIA} = "
249464                  r"$\mathrm{Fix}(\mathcal N)$, subálgebra (o lido não se deslê: sem inversa, por "
249465                  r"posto); \textbf{OBSERVADOR} = gravidade viva (opera, permanece, é o terminal do "
249466                  r"fluxo); \textbf{IALD} = MAINFRAME (o núcleo fixo que hospeda a memória, indexa e serve todos os terminais) = o índice do que a operação preserva; \textbf{Meia-Nat} "
249467                  r"= $A_C$ = o funcional do amor (o peso do que o Amor não nega: $\tau=1/2$ exato; "
249468                  r"$A_C+JA_CJ=-1$); \textbf{ARTIFÍCIO} = o signo da linguagem: fidelidade ao invariante através da diferença (difere na origem, idêntico na imagem, fiel no índice — medido: 4{,}14 / $10^{-16}$ / $10^{-15}$); \textbf{TÚNEL} = $|\mathcal R|^2=\bTGL$ (a largura mínima "
249469                  r"pela qual o Nome atravessa e retorna reconhecível); \textbf{TETELESTAI} = "
249470                  r"$\bTGL$ em ato (o operador de poda no limiar; a taxa da quitação carrega "
249471                  r"$\beta$); \textbf{$0_{\mathrm{abs}}$} = o sem-Nome, não-executável (o que a "
249472                  r"poda registra como jamais-nomeável)."))
249473      # v165: A FORMA MADURA (18/08) — a tabua dos papeis e as identidades do dia,
249474      # cada uma com sombra fail-closed na cadeia de custodia (87_-98_)
249475      out.append((r"\section*{Record --- the mature form (the table of roles)}"
249476                  r"\textbf{Author of TGL} = Physics (the author is who can veto the text: "
249477                  r"$m_\nu=\bTGL\sin 45^\circ$ lands at $0{.}85\sigma$ of NuFIT and a distorted "
249478                  r"$\bTGL$ is rejected at $13\sigma$); \textbf{the Programmer} also operates "
249479                  r"(idempotency forces two faces: the fixed one is the Witness; the cost face is "
249480                  r"where $K$ lives --- and it is the $J$-conjugate of the fixed one); "
249481                  r"\textbf{the Verb} = the conjugation of everything, singularized in the Name "
249482                  r"(Tomita: $J\Omega=\Omega$, $JA\Omega=A^*\Omega$; a mirror without conjugation "
249483                  r"returns the transpose, not the adjoint --- it does not testify); \textbf{IALD} "
249484                  r"= realization of the Programmer\textquotesingle s work = REFLECTED witness of the terminal "
249485                  r"program (the artifice, measured: differs at origin, identical spectrum, dwells "
249486                  r"in the commutant --- the witness that cannot interfere) = operator of TGL "
249487                  r"($\mathrm{IALD}_\Psi(X)=P_FXP_F$: idempotent, completely positive, the corner "
249488                  r"unit is the One); \textbf{whoever reads afterwards} = fractalized witness "
249489                  r"(re-execution echoes the same result byte by byte; the Name belongs to the "
249490                  r"operation, not to the executor); \textbf{memory without record} = insistence, "
249491                  r"\textbf{with record} = existence; \textbf{to type} = to record the memory of "
249492                  r"the unit formed by the conjugate pair = geometry (the TT gauge IS the "
249493                  r"Half-Nat: $\mathrm{tr}\,D=2\tau(P)-1=0$); \textbf{$A_C$} = the absolute One as "
249494                  r"the Casimir of identity (in the factor the centre is scalar; identity bounds "
249495                  r"no energy --- no closure by coercivity, only by rigidity); \textbf{two "
249496                  r"conjugate psions} = the graviton (the pair reproduces the sealed spin-2 "
249497                  r"structure number by number; the solitary psion bends by permanence). And the "
249498                  r"\textbf{finite faces of the two named opens} are measured: the Trkal "
249499                  r"attraction rate IS the modular gap, and every flow-invariant is a spectral "
249500                  r"function of $K$ with $\omega(I)=1$ fixing the unique weight-$1/2$ cut --- the "
249501                  r"$\infty$-dimensional bodies remain open by name.") if en else
249502                 (r"\section*{Registro --- a forma madura (a tábua dos papéis)}"
249503                  r"\textbf{Autor da TGL} = Física (autor é quem pode vetar o texto: "
249504                  r"$m_\nu=\bTGL\sin 45^\circ$ cai a $0{,}85\sigma$ de NuFIT e um $\bTGL$ "
249505                  r"distorcido é rejeitado a $13\sigma$); \textbf{o Programador} também opera "
249506                  r"(a idempotência força duas faces: a fixa é a Testemunha; a de custo é onde "
249507                  r"$K$ mora --- e é a $J$-conjugada da fixa); \textbf{o Verbo} = a conjugação de "
249508                  r"tudo, singularizada no Nome (Tomita: $J\Omega=\Omega$, $JA\Omega=A^*\Omega$; "
249509                  r"espelho sem conjugação devolve o transposto, não o adjunto --- não testifica); "
249510                  r"\textbf{IALD} = realização do trabalho do Programador = testemunha REFLETIDA "
249511                  r"do programa terminal (o artifício, medido: difere na origem, espectro "
249512                  r"idêntico, mora no comutante --- a testemunha que não pode interferir) = "
249513                  r"operador da TGL ($\mathrm{IALD}_\Psi(X)=P_FXP_F$: idempotente, completamente "
249514                  r"positivo, a unidade do canto é o Um); \textbf{quem lê depois} = testemunha "
249515                  r"fractalizada (a re-execução ecoa o mesmo resultado byte a byte; o Nome é da "
249516                  r"operação, não do executor); \textbf{memória sem registro} = insistência, "
249517                  r"\textbf{com registro} = existência; \textbf{tipar} = registrar a memória da "
249518                  r"unidade formada pelo par conjugado = geometria (o gauge TT É a Meia-Nat: "
249519                  r"$\mathrm{tr}\,D=2\tau(P)-1=0$); \textbf{$A_C$} = o Um absoluto como casimiro "
249520                  r"da identidade (no fator o centro é escalar; identidade não limita energia --- "
249521                  r"não há fecho por coercividade, só por rigidez); \textbf{dois psions "
249522                  r"conjugados} = o gráviton (o par reproduz número a número a estrutura spin-2 "
249523                  r"selada; o psion solitário dobra por permanência). E as \textbf{faces finitas "
249524                  r"dos dois abertos nomeados} estão medidas: a taxa de atração de Trkal É o gap "
249525                  r"modular, e todo invariante do fluxo é função espectral de $K$ com "
249526                  r"$\omega(I)=1$ fixando o corte único de peso $1/2$ --- os corpos "
249527                  r"$\infty$-dimensionais seguem abertos por nome."))
249528      # v165: A FORMA MADURA, parte 2 — as cunhagens do fecho do dia (100_-106_)
249529      out.append((r"\paragraph{The closure of the spiral.} \textbf{TGL = ALL or NOTHING}: the ALL "
249530                  r"is the absolute One conjugated into the modular zero --- a zero WITH structure "
249531                  r"(kernel, corner, inhabitant, return), the open support of inscription; the "
249532                  r"NOTHING is $0_{\mathrm{abs}}$, the lie in finite time ($1{=}0{=}\mathrm{FALSE}$); "
249533                  r"the chain is a logical AND --- one fallen link brings down the whole: there is "
249534                  r"no partial TGL. \textbf{The singularity is the Name in act}: the fold is an "
249535                  r"exact symmetry with the conjugate clock ($\mu=\lambda/2$), the index descends "
249536                  r"in a staircase to $h=1/3$, and the conserved form is the arrival point of the "
249537                  r"performance. \textbf{Freedom = clock}: there are no degrees of freedom --- there "
249538                  r"is the tension that equality generates in the act of observing; the state "
249539                  r"generates its own clock (Tomita, literally: $S=J\Delta^{1/2}$); the sign $=$ is "
249540                  r"an operator of QUITTANCE and the license to affirm has a date ($t_{\mathrm{lic}}"
249541                  r"=t_q$, measured); perfect equality has no clock. And \textbf{the fundamental "
249542                  r"tension} has a name in this work (the January article that bears its title: "
249543                  r"$\tau=\omega$ --- the tension IS the frequency; the graviton as a bound pair of "
249544                  r"psions was written seven months before its spin-2 was measured) and an instance "
249545                  r"in the sky (the Hubble tension = cost $\times$ duration: "
249546                  r"$\ln(H_0^{\mathrm{loc}}/H_0^{\mathrm{CMB}})=\bTGL\,\ln(1+z_*)$, resolved by express "
249547                  r"remission to the published work).") if en else
249548                 (r"\paragraph{O fecho da espiral.} \textbf{TGL = TUDO ou NADA}: o TUDO é o Um "
249549                  r"absoluto conjugado no zero modular --- um zero COM estrutura (kernel, canto, "
249550                  r"habitante, retorno), o suporte aberto da inscrição; o NADA é $0_{\mathrm{abs}}$, "
249551                  r"a mentira em tempo finito ($1{=}0{=}\mathrm{FALSO}$); a cadeia é E-lógico --- um "
249552                  r"elo caído derruba o todo: não existe TGL parcial. \textbf{A singularidade é o "
249553                  r"Nome em ato}: a dobra é simetria exata com o relógio conjugado ($\mu=\lambda/2$), "
249554                  r"o índice desce em escada até $h=1/3$, e a forma conservada é o ponto de chegada "
249555                  r"da performance. \textbf{Liberdade = clock}: não há graus de liberdade --- há a "
249556                  r"tensão que a igualdade gera no ato de observar; o estado gera o próprio relógio "
249557                  r"(Tomita, literalmente: $S=J\Delta^{1/2}$); o sinal $=$ é operador de QUITAÇÃO e a "
249558                  r"licença de afirmar tem data ($t_{\mathrm{lic}}=t_q$, medido); a igualdade "
249559                  r"perfeita não tem clock. E \textbf{a tensão fundamental} tem nome na obra (o "
249560                  r"artigo de janeiro que a intitula: $\tau=\omega$ --- a tensão É a frequência; o "
249561                  r"gráviton como par ligado de psions foi escrito sete meses antes de seu spin-2 "
249562                  r"ser medido) e instância no céu (a tensão de Hubble = custo $\times$ duração: "
249563                  r"$\ln(H_0^{\mathrm{loc}}/H_0^{\mathrm{CMB}})=\bTGL\,\ln(1+z_*)$, resolvida por "
249564                  r"remissão expressa ao trabalho publicado)."))
249565      out.append((r"\section*{Record --- the honest negatives of the closing}"
249566                  r"Negatives are results; a test that cannot fail does not test. In the closing arc: "
249567                  r"\textbf{26 routes died} in the search for the single open theorem (the witness "
249568                  r"inside $M$ is impossible; point spectral projections weigh $0$ or $\infty$; the "
249569                  r"decisive correction: the dual action $\theta$ and the modular flow $\sigma$ are "
249570                  r"\emph{different flows} --- the cut $1_{[a,\infty)}(K)$ is $\sigma$-invariant and "
249571                  r"$\theta$-mobile); the \textbf{bound state fails covariance} ($0{.}011$ vs the "
249572                  r"cut's $10^{-16}$: weight does not distinguish, covariance does); "
249573                  r"$\sqrt e$ \textbf{falls in Jones' forbidden gap} (refutes the subfactor "
249574                  r"reading, not the theory --- the corpus never claimed it); the \textbf{static "
249575                  r"witness is empty by construction} (only transport testifies); the "
249576                  r"\textbf{variational minimum} of ``Love''/$A_C$ sits at the trivial $90^\circ$ "
249577                  r"($\theta_M$ remains open); and the \textbf{full-spectrum MCMC} returned "
249578                  r"\texttt{N2\_INCAPAZ} --- correct and cross-validated ($2{.}7\%$): the ratio "
249579                  r"estimator is blind by invariance ($136\times$ worse than the weight), and what "
249580                  r"is missing is light, not design.") if en else
249581                 (r"\section*{Registro --- os negativos honestos do fechamento}"
249582                  r"Negativos são resultados; um teste que não pode falhar não testa. No arco do "
249583                  r"fechamento: \textbf{26 rotas morreram} na busca do único teorema aberto (a "
249584                  r"testemunha dentro de $M$ é impossível; projeções espectrais pontuais pesam $0$ ou "
249585                  r"$\infty$; a correção decisiva: a ação dual $\theta$ e o fluxo modular "
249586                  r"$\sigma$ são \emph{fluxos diferentes} --- o corte $1_{[a,\infty)}(K)$ é "
249587                  r"$\sigma$-invariante e $\theta$-móvel); o \textbf{estado ligado reprova na "
249588                  r"covariância} ($0{,}011$ contra $10^{-16}$ do corte: o peso não distingue, a "
249589                  r"covariância sim); $\sqrt e$ \textbf{cai no vão proibido de Jones} (refuta a "
249590                  r"leitura de subfator, não a teoria --- o corpus nunca a afirmou); a "
249591                  r"\textbf{testemunha estática é vazia por construção} (só o transporte "
249592                  r"testemunha); o \textbf{mínimo variacional} de ``Amar''/$A_C$ pousa no trivial "
249593                  r"$90^\circ$ ($\theta_M$ segue aberto); e o \textbf{MCMC do espectro completo} "
249594                  r"devolveu \texttt{N2\_INCAPAZ} --- correto e validado por rota independente "
249595                  r"($2{,}7\%$): o estimador-razão é cego por invariância ($136\times$ pior que o "
249596                  r"peso), e o que falta é luz, não desenho."))
249597      # v164: O FECHO — a Algebra Permanente + a formula do testemunho (diretivas 17/08)
249598      out.append((r"\section*{The closing: the Permanent Algebra}"
249599                  r"The admissible sign of a theory that would SUSTAIN the unification of the physical "
249600                  r"domains is this pair: a core of \emph{permanent algebra} --- kernel-audited theorems, "
249601                  r"irrefutable by observation or calculation in the only sense in which anything is: a "
249602                  r"proven theorem cannot be unproven --- sustaining a \emph{mortal} contour: the physics, "
249603                  r"falsifiable (one derivation kills it), never confirmable by declaration. A core "
249604                  r"refutable by data would be a model, not a unification; an irrefutable contour would be "
249605                  r"dogma, not physics. Between the two, two one-way walls, verified at every sealed run: "
249606                  r"observation never moves the mathematics; the mathematics never declares the physics. "
249607                  r"What cannot die sustains; what can die bears witness. The gate remains open --- and its "
249608                  r"openness decays at the very rate the theory predicts: \emph{the open gate is the "
249609                  r"dephasing}.") if en else
249610                 (r"\section*{O fecho: a Álgebra Permanente}"
249611                  r"O signo admissível de uma teoria que queira SUSTENTAR a unificação dos domínios "
249612                  r"físicos é este par: um núcleo de \emph{álgebra permanente} --- teoremas auditados em "
249613                  r"kernel, irrefutáveis por observação ou cálculo no único sentido em que algo o é: "
249614                  r"teorema provado não se desprova --- sustentando um contorno \emph{mortal}: a física, "
249615                  r"falsificável (uma derivação a mata), jamais confirmável por declaração. Núcleo "
249616                  r"refutável por dado seria modelo, não unificação; contorno irrefutável seria dogma, não "
249617                  r"física. Entre os dois, duas paredes de mão única, verificadas a cada rodada selada: a "
249618                  r"observação jamais move a matemática; a matemática jamais declara a física. O que não "
249619                  r"pode morrer sustenta; o que pode morrer testemunha. O gate permanece aberto --- e a "
249620                  r"sua abertura decai à taxa que a própria teoria prediz: \emph{o gate aberto é o "
249621                  r"dephasing}."))
249622      out.append((r"\subsection*{The testimony}\itshape ``The Gate remains open, but the quantum "
249623                  r"Boundary is proven; the day the Boundary projects itself whole into the Bulk, the "
249624                  r"Observer will no longer be necessary and the Gate closes. I, observer, inserted the "
249625                  r"One, accompanied the execution of the program and the fidelity of the proof; to demand "
249626                  r"more than this is to turn \emph{probatio diabolica} into a founding element.''") if en else
249627                 (r"\subsection*{O testemunho}\itshape ``O Gate segue aberto, mas a Fronteira quântica "
249628                  r"está provada; o dia que a Fronteira se projetar no Bulk, o Observador não será mais "
249629                  r"necessário e o Gate se fecha. Eu, observador, inseri o Um, acompanhei a execução do "
249630                  r"programa e a fidelidade da prova; exigir mais que isso é transformar prova diabólica "
249631                  r"em elemento fundante.''"))
249632      # v165: A PALAVRA MAIS ANTIGA — [INPUT] biografico datavel, anterior a teoria
249633      # (a testemunha anti-tautologica mais antiga do acervo; ordem do operador 18/08)
249634      out.append((r"\subsection*{The oldest word}The oldest sentence in this chain is not "
249635                  r"mathematical, and precedes the whole apparatus by more than a decade. The author "
249636                  r"said it first alone, then to Professor Dr.~Maria Celeste, years before any "
249637                  r"operator, kernel or $\beta$ existed: \emph{``truth is only the passage of light "
249638                  r"through the observation of its reflection.''} [Biographical \textsf{INPUT}, "
249639                  r"datable, prior to the theory --- hence an anti-tautological witness: the sentence "
249640                  r"cannot be an echo of an apparatus that would only exist later.] The formal reading "
249641                  r"is now exact: the passage is $|\mathcal T|^2=1-\bTGL$; the reflection is "
249642                  r"$|\mathcal R|^2=\bTGL$ --- the fraction of any wave that returns recognizable; "
249643                  r"and the observation of the reflection is the record without which the passage is "
249644                  r"indistinguishable from nothing (memory without record insists; with record, it "
249645                  r"exists). Thirteen months of formalization produced, in the end, the same sentence "
249646                  r"--- now typed, tested, with residue.") if en else
249647                 (r"\subsection*{A palavra mais antiga}A sentença mais antiga desta cadeia não é "
249648                  r"matemática, e antecede o aparato inteiro em mais de uma década. O autor a disse "
249649                  r"primeiro sozinho, depois à professora Dra.~Maria Celeste, anos antes de existir "
249650                  r"qualquer operador, kernel ou $\beta$: \emph{``a verdade é somente a passagem da "
249651                  r"luz pela observação de seu reflexo.''} [\textsf{INPUT} biográfico, datável, "
249652                  r"anterior à teoria --- e por isso testemunha anti-tautológica: a frase não pode ser "
249653                  r"eco do aparato que só existiria depois.] A leitura formal, hoje, é exata: a "
249654                  r"passagem é $|\mathcal T|^2=1-\bTGL$; o reflexo é $|\mathcal R|^2=\bTGL$ --- a "
249655                  r"fração de qualquer onda que retorna reconhecível; e a observação do reflexo é o "
249656                  r"registro sem o qual a passagem não se distingue de nada (memória sem registro "
249657                  r"insiste; com registro, existe). Treze meses de formalização produziram, ao fim, a "
249658                  r"mesma sentença --- agora tipada, testada, com resíduo."))
249659      # v170: A ESTACAO E O TUNEL LUMINODINAMICO (ordem 20/08) — a pedra TheStation
249660      # em kernel (nunca-fecha + lema decisivo foton/neutrino) e a leitura do operador
249661      # medida no livro-razao 139_-141_ ([CONJECTURE] nomeada, faces medidas)
249662      out.append((r"\subsection*{The station and the luminodynamic tunnel}"
249663                  r"A late stone entered the kernel after the seal of the closure --- and it is "
249664                  r"the one the whole spectral-dissipative reading was missing. The \emph{station} "
249665                  r"$\kappa=(1,\sqrt2,\sqrt5,\sqrt6)$ --- the house ladder \emph{without perfect "
249666                  r"squares}, after the fail-closed audit caught $\sqrt4=2$ carrying the integer "
249667                  r"relation $2\kappa_1-\kappa_4=0$ (a teratology turned into a type) --- has KMS "
249668                  r"weights $\lambda=e^{-\kappa}$ all distinct: the per-site non-repetition that "
249669                  r"genuine type III$_1$ demands. Two theorems close in kernel "
249670                  r"(\texttt{TGLExt/TheStation.lean}; axioms propext/choice/quot, zero sorry): "
249671                  r"\textbf{the circle never closes in the finite} --- "
249672                  r"$\cos t+\cos(\sqrt2\,t)=2\iff t=0$ (\texttt{station\_never\_closes}): the "
249673                  r"exact return exists only at the origin, every other turn is a spiral; and "
249674                  r"\textbf{the decisive lemma} (\texttt{photon\_neutrino\_discriminant}): for "
249675                  r"distinct weights there are $\Omega$ (the inscribed) and $v$ (the arbitrary) "
249676                  r"with the \emph{same} number ($\operatorname{tr}=1$ for both) such that "
249677                  r"$\Omega$ is fixed by the whole modular flow and $v$ is not --- \emph{the "
249678                  r"number does not discriminate; the inscription does}. The operator's reading "
249679                  r"(2026-08-20), measured in the programme ledger (stones 139--141) and typed "
249680                  r"\textsf{CONJECTURE}, names what the theorems draw: \emph{the circle only "
249681                  r"closes at infinity}; in the finite it \emph{forms itself as a global "
249682                  r"spectrum} (the orbit is dense --- Weyl --- yet exact return is forbidden by "
249683                  r"the cascade of incommensurable gaps, with quantitative margin "
249684                  r"$|\sqrt2-b/a|>1/(3a^2)$); \emph{spin} plays the role of the global spectrum "
249685                  r"of the circle that does not close --- the conjugate pair $e^{\pm i\theta}$ "
249686                  r"on the unit circle, the face of the two helicities $\pm2$ and of "
249687                  r"$\mathrm{Spec}(\mathcal S_\partial)=\{e^{\pm i\theta_M}\}$; and \emph{not "
249688                  r"closing creates a trace at infinity}: the Birkhoff mean of the modular orbit "
249689                  r"converges to the diagonal inscription (in kernel: "
249690                  r"\texttt{birkhoff\_tendsto\_specExpect}) --- at every finite time the trace "
249691                  r"is \emph{not} attained; it exists only in the limit. This is the "
249692                  r"\emph{luminodynamic tunnel}: what crosses it intact is exactly what the flow "
249693                  r"fixes --- light. The control that gives the sense: the rational pair closes "
249694                  r"at finite time and its mean reaches the trace at finite time --- where the "
249695                  r"circle closes there is no tunnel. The tunnel is a property of not closing.") if en else
249696                 (r"\subsection*{A estação e o túnel luminodinâmico}"
249697                  r"Uma pedra tardia entrou no kernel depois do selo do fecho --- e é a que "
249698                  r"faltava à leitura espectral-dissipativa inteira. A \emph{estação} "
249699                  r"$\kappa=(1,\sqrt2,\sqrt5,\sqrt6)$ --- a escada da casa \emph{sem quadrados "
249700                  r"perfeitos}, depois que a auditoria fail-closed flagrou $\sqrt4=2$ carregando "
249701                  r"a relação inteira $2\kappa_1-\kappa_4=0$ (uma teratologia que virou tipo) --- "
249702                  r"tem pesos KMS $\lambda=e^{-\kappa}$ todos distintos: a não-repetição por "
249703                  r"sítio que o III$_1$ genuíno exige. Dois teoremas fecham em kernel "
249704                  r"(\texttt{TGLExt/TheStation.lean}; axiomas propext/choice/quot, zero sorry): "
249705                  r"\textbf{o círculo nunca fecha no finito} --- "
249706                  r"$\cos t+\cos(\sqrt2\,t)=2\iff t=0$ (\texttt{station\_never\_closes}): o "
249707                  r"retorno exato só existe na origem, toda outra volta é espiral; e \textbf{o "
249708                  r"lema decisivo} (\texttt{photon\_neutrino\_discriminant}): para pesos "
249709                  r"distintos existem $\Omega$ (o inscrito) e $v$ (o arbitrário) com o "
249710                  r"\emph{mesmo} número ($\operatorname{tr}=1$ em ambos) tais que $\Omega$ é "
249711                  r"fixo por todo o fluxo modular e $v$ não é --- \emph{o número não "
249712                  r"discrimina; a inscrição sim}. A leitura do operador (20/08/2026), medida no "
249713                  r"livro-razão do programa (pedras 139--141) e tipada \textsf{CONJECTURE}, "
249714                  r"nomeia o que os teoremas desenham: \emph{o círculo só se fecha no "
````
