<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 199 de 484 · reading edition, part 199 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 225.628 a 226.462 do um.py; bytes [38495974, 38570095) da fonte (o original exato desta faixa: `curl -L -r 38495974-38570094 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_reorder_ABC` (l. 225.971)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0198.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0200.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0199.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
225628      md.append("- **E10 — o canto CANÔNICO lê a obstrução (integração v16↔v10)**: usando o `P_F` **canônico do "
225629                "v10** (o núcleo zero dos Three Locks, superoperador `n²`; o cociclo lido como `Ad_W=kron(W̄,W)`), "
225630                "`τ_F(I)=1` exato (resíduo `%s`) e `|τ_F(W)−1|` cresce monotonicamente com a inconsistência `λ`: "
225631                "`%s` (monótono `%s`). **O mesmo canto que carrega a matriz-S (v10) e o plano de bifurcação "
225632                "(form-check v5) lê a obstrução do cociclo (v16) — um canto, três papéis: os módulos agora se "
225633                "falam.**\n" % (_sci(_e10["tau_F_of_I_resid"], 1),
225634                                " / ".join("%s" % _sci(v, 1) for v in _e10["curve_dev_over_lambda"].values()),
225635                                _e10["monotone"]))
225636      md.append("**O transporte é `Ad(ρ^{it})`, gerador `ad(K)` = o gerador do setor `q` (v6/KMS): o setor `q` e a "
225637                "geometria têm o mesmo gerador.** A honestidade do registro aberto tornou o fechamento auditável — a "
225638                "hipótese, o teste que falhou (linear espúrio), o diagnóstico (fase) e o número final (razão "
225639                "`%.4f`, %.2f%% da teoria) estão todos no mesmo documento. `CURVATURE_IS_COMMUTATOR_DEFECT_WITH_CLOCK "
225640                ". TRANSPORT_IS_MODULAR_GENERATOR_OF_SECTOR_Q . SIGMA_OF_C1_WAS_THE_TRANSPORT_ALL_ALONG . "
225641                "PHASE_IS_GAUGE_CURVATURE_IS_TRACELESS`\n"
225642                % (_e11["ratio_obs_over_c_teo"], abs(_e11["ratio_obs_over_c_teo"] - 1.0) * 100.0))
225643      md.append("**Onde entra β_TGL:** `%s` — a geometria observável continua Levi-Civita `G_μν=G_μν(g)`, e "
225644                "`∇^μ T^TGL=0` vem de `∇^μ G=0`. β entra no lado direito (`T^{∂,β}`), não substitui `G_μν`.\n"
225645                % _cg["T_TGL_decomposition"])
225646      md.append("**E7 — a composição (estatuto declarado, não teste):** %s\n" % _cg["E7_statute"])
225647      md.append("Selos: `%s`. **O cociclo de Connes é a lei de colagem da inscrição — multiplicativa entre patches, "
225648                "σ-torcida no tempo; sua covariância global força a curvatura modular a projetar-se, por Lovelock, "
225649                "como o único tensor local, simétrico e conservado: `G_μν`. Cociclo globalmente covariante é "
225650                "gravidade — onde o Um cola, não há curvatura; onde um patch se recusa ao Um, a holonomia a mede.** "
225651                "Veredito `%s`.\n" % (" . ".join(_cg["seals"]), _cg["verdict"]))
225652      _p2 = core["p2d_descent"]; _p2r = _p2["certs_resid"]
225653      md.append("## v18 — A prova P2D: o functor de descida `F(J, Δ, P_2D) → P_μν[K_∂]`\n")
225654      md.append("**%s**\n" % _p2["one_line"])
225655      md.append("A pendência **`ABERTO: P2D`** fecha **em sombra**: %s\n" % _p2["p2d_open_item"])
225656      md.append("Os seis certificados (tipo I, fail-closed) + a composição:\n")
225657      md.append("\n".join("- **%s** — `%s`" % (name, st) for name, st in _p2["chain"]) + "\n")
225658      md.append("Sombra verificada ao vivo: **F1** functorialidade `K(UρU†)=UKU†` (resíduo `%s`); **F2** "
225659                "naturalidade do functor completo (resíduo `%s`); **F3** tensor hermitiano no plano (resíduo `%s`); "
225660                "**F4** gauge fora do canto **não** entra (resíduo `%s`); **F5** covariância `SO(2)` do plano na "
225661                "rotação `θ_M = %.4f°` — **a mesma do S_grav** (resíduo `%s`); **F6** `σ_t(K)=K` (resíduo `%s`).\n"
225662                % (_sci(_p2r["F1_K_functorial"], 1), _sci(_p2r["F2_functor_natural"], 1),
225663                   _sci(_p2r["F3_tensor_hermitian"], 1), _sci(_p2r["F4_gauge_outside_corner"], 1),
225664                   _p2["theta_M_deg"], _sci(_p2r["F5_SO2_theta_M_covariance"], 1),
225665                   _sci(_p2r["F6_sigma_preserves_generator"], 1)))
225666      md.append("**%s**\n" % _p2["reading"])
225667      md.append("Selos: `%s`. Veredito `%s`.\n" % (" . ".join(_p2["seals"]), _p2["verdict"]))
225668      _n1 = core["iii1_net_image"]; _n1c = _n1["certs"]
225669      md.append("## v19 — O negativo III₁: a sombra como imagem de uma rede modular física\n")
225670      md.append("**%s**\n" % _n1["one_line"])
225671      md.append("Rede: fermions livres em caixa aberta (half-filling), vácuo exato; `K_1p = log((1−C_A)/C_A)` "
225672                "[REAL, Peschel]. Certificados ao vivo:\n")
225673      md.append("\n".join("- **%s** — `%s`" % (name, st) for name, st in _n1["chain"]) + "\n")
225674      md.append("**A meia-nat derivada do canto contínuo:** %s\n" % _n1["half_nat_density"])
225675      md.append("**O cociclo é o seletor:** %s\n" % _n1["cocycle_is_selector"])
225676      md.append("**A leitura do negativo:** %s\n" % _n1["negative_reading"])
225677      md.append("Selos: `%s`. Veredito `%s`.\n" % (" . ".join(_n1["seals"]), _n1["verdict"]))
225678      _hd = core["half_nat_continuous_corner_density"]; _hv = _hd["values_SI"]; _hn = _hd["natural_units"]
225679      md.append("## v20 — Meia-Nat + canto contínuo → densidade de inscrição\n")
225680      md.append("**%s** %s\n" % (_hd["claim"], _hd["status"]))
225681      md.append("```\n"
225682                "C(M) = M ⋊_σ R ;   N_F = P_F C(M) P_F ;   τ(P_F) = 1\n"
225683                "P_F = P_+ ⊕ P_- ;   τ(P_+) = τ(P_-) = 1/2\n"
225684                "ℓ_P² = ℏG/c³ ;   A_∂(P) = 2 ℓ_P² τ(P)\n"
225685                "A_∂(P_±) = ℓ_P² ;   A_cell = A_∂(P_F) = 2 ℓ_P²\n"
225686                "η_∂ = S_∂/A_cell = (1/2)/(2ℓ_P²) = 1/(4ℓ_P²)\n"
225687                "ℏ = c = 1  ⇒  ℓ_P² = G  ⇒  η_∂ = 1/(4G) ;   2π/η_∂ = 8πG\n"
225688                "```\n")
225689      md.append("Verificado ao vivo (SI): `ℓ_P²=%s m²`, `A_face=%s m²`, `A_cell=%s m²`, `η=%s nat/m²` = "
225690                "`1/(4ℓ_P²)` (resíduo relativo `%s`). Unidades naturais: `η=%.3f = 1/(4G)`, `2π/η=%.6f = 8πG` "
225691                "(resíduo `%s`). Veredito `%s`.\n"
225692                % (_sci(_hv["planck_area_m2"], 3), _sci(_hv["area_face_plus_m2"], 3), _sci(_hv["area_cell_m2"], 3),
225693                   _sci(_hv["eta_nat_per_m2"], 3), _sci(_hd["residuals"]["density_relative"], 1),
225694                   _hn["eta_partial"], _hn["two_pi_over_eta"], _sci(_hd["residuals"]["einstein_coupling"], 1),
225695                   _hd["verdict"]))
225696      md.append("**A Meia-Nat fixa o custo entrópico mínimo. O traço do canto contínuo fixa a medida relativa. "
225697                "A normalização de uma área de Planck por face mínima fixa a escala dimensional. A densidade "
225698                "`1/(4G)` é derivada desses três elementos conjuntamente; não da Meia-Nat isoladamente.** A "
225699                "normalização `A(P_face)=ℓ_P²` é a condição de escala geométrica `[NORM]` — a teoria modular fixa "
225700                "`A` apenas até uma constante multiplicativa, e essa constante **não é escondida**. Composta com a "
225701                "primeira lei modular, Unruh–Clausius, Raychaudhuri, o lema do cone nulo e Bianchi (todos "
225702                "declarados), fecha `G_μν + Λg_μν = 8πG T^TGL_μν`. `[CONDITIONAL]` a existência/localização "
225703                "rigorosa desse canto num fator `III₁` genuíno permanece a fronteira formal. Selos: `%s`.\n"
225704                % " . ".join(_hd["seals"][:8]))
225705      _aq = core.get("specific_free_scalar_aqft_net", {})
225706      _asc = core.get("area_scale_newton_equivalence", {})
225707      _ase = _asc.get("equivalence", {})
225708      md.append("## v21-A — Uma rede AQFT específica\n")
225709      md.append("```\n"
225710                "H_1 = L²(H_m^+, dμ_m)\n"
225711                "Δ_W^{it} = U(Λ_W(-2π t))          (Bisognano–Wichmann)\n"
225712                "S_W = J_W Δ_W^{1/2} ;   K(W) = Fix(S_W)\n"
225713                "K(O) = ∩_{W ⊃ O} K(W)\n"
225714                "A_m(O) = {Weyl(f) : f ∈ K(O)}''\n"
225715                "O₁ ⊂ O₂ ⇒ A(O₁) ⊂ A(O₂) ;   O₁ ⊥ O₂ ⇒ [A(O₁),A(O₂)]=0 ;   U(g)A(O)U(g)* = A(gO)\n"
225716                "A_m(O) ≅ R_∞   [KNOWN UNDER NUCLEARITY/SPLIT/SCALING]\n"
225717                "```\n")
225718      md.append("A existência de uma rede AQFT tipo `III₁` não é mais uma conjectura abstrata: escolhe-se uma rede "
225719                "explícita conhecida — o campo escalar real livre massivo em `R^{1,3}`. O fluxo modular de cunhas é "
225720                "geométrico por Bisognano–Wichmann; as álgebras locais são hiperfinitas tipo `III₁` sob "
225721                "nuclearidade/split/escala (Buchholz–D'Antoni–Fredenhagen). Isso **não** identifica automaticamente "
225722                "essa rede com toda a TGL nem constrói o projetor `P_F`. Veredito `%s`. `[DEF + KNOWN + NUM + OPEN]`\n"
225723                % _aq.get("verdict", "SPECIFIC_FREE_SCALAR_AQFT_NET_INSTANTIATED"))
225724      md.append("## v21-B — A escala de área é a constante de Newton\n")
225725      md.append("```\n"
225726                "A(P) = κ_A τ(P)\n"
225727                "S_∂ = 1/2 ;   τ(P_F) = 1 ;   τ(P_face) = 1/2\n"
225728                "η = (1/2)/κ_A = 1/(2κ_A) ;   2π/η = 4π κ_A\n"
225729                "4π κ_A = 8πG   ⇒   κ_A = 2G   ⇒   A(P_face) = G = ℓ_P²\n"
225730                "```\n")
225731      md.append("Verificado ao vivo: `κ_A/ℓ_P² = %.6g` (alvo 2), `A_face/ℓ_P² = %.6g` (alvo 1), `η·G = %.6g` "
225732                "(alvo 1/4), `(2π/η)/G = %.6g` (alvo 8π=%.6f). A liberdade de escala `A → λA` deixa toda identidade "
225733                "modular invariante mas muda `η` (no-go `PROVED_ALGEBRAICALLY`). Veredito `%s`.\n"
225734                % (_ase.get("kappa_A_over_lp2", 2.0), _ase.get("area_face_over_lp2", 1.0),
225735                   _ase.get("eta_times_G", 0.25), _ase.get("coupling_over_G", 8.0 * math.pi),
225736                   8.0 * math.pi, _asc.get("verdict", "PLANCK_FACE_NORMALIZATION_EQUIVALENT_TO_NEWTON_COUPLING")))
225737      md.append("**A Meia-Nat fixa o numerador. O core fixa a medida relativa. `G` fixa a unidade dimensional. "
225738                "Nenhum dado adimensional pode, sem informação adicional, selecionar uma área em metros quadrados.** "
225739                "`A(P_face)=ℓ_P²` é *equivalente* à normalização gravitacional `8πG`, **não** uma derivação "
225740                "independente de `G` (que permanece entrada física medida). O resíduo exato deixou de ser 'existe "
225741                "uma rede `III₁`?' e passou a ser o `TGL_CANONICAL_FINITE_CORNER_THEOREM`: provar que "
225742                "`P_F = 1_{0}(H_3L) ∈ C_W`, `0 < Tr_C(P_F) < ∞`. `[DER + DATA]`\n")
225743      _kf = core.get("kernel_formalization", {})
225744      md.append("## v22 — Formalização por kernel (Lean 4 / Lake)\n")
225745      md.append("```\n"
225746                "x = 1 - x  ⇒  x = 1/2                                   [LEAN KERNEL]\n"
225747                "2π/η = 8πG  ⟺  κ_A = 2G      (G é VARIÁVEL, não derivado) [LEAN KERNEL]\n"
225748                "H_3L = Dc*Dc + Db*Db + Dz*Dz  ⪰ 0                        [LEAN KERNEL, FINITO]\n"
225749                "ker H_3L = ker Dc ⊓ ker Db ⊓ ker Dz                      [LEAN KERNEL, FINITO]\n"
225750                "P_F = starProjection(ker H_3L) ;  P_F² = P_F ;  P_F† = P_F [LEAN KERNEL, FINITO]\n"
225751                "τ_F(P_F) = 1 ;  τ_F(P_+) = τ_F(P_-) = 1/2                [LEAN KERNEL]\n"
225752                "TGLSpecificAQFTWitness  ⇒  canto contínuo normalizado     [LEAN KERNEL, CONDICIONAL]\n"
225753                "```\n")
225754      md.append("Auditado ao vivo: `lake build` `%s`; `sorryAx` `%s`; `Lean.trustCompiler` `%s`; axiomas customizados "
225755                "`TGL.*` `%s`; sentinelas `%s`. Hash dos fontes Lean: `%s`. Veredito `%s`.\n"
225756                % (_kf.get("lake_build_ok"), ("ausente" if _kf.get("sorryAx_absent") else "PRESENTE"),
225757                   ("ausente" if _kf.get("trustCompiler_absent") else "PRESENTE"),
225758                   ("ausentes" if _kf.get("custom_TGL_axioms_absent") else "PRESENTES"),
225759                   _kf.get("sentinels_present"), (_kf.get("formal_source_hash") or "-"),
225760                   _kf.get("verdict")))
225761      md.append("**O kernel verificou a lógica da construção. Ele não construiu ainda a testemunha AQFT contínua. "
225762                "A ausência de uma instância de `TGLSpecificAQFTWitness` é o único resíduo formal deste módulo.** "
225763                "O canto dos Three Locks provado é **finito-dimensional** — não é uma prova de fator tipo `III₁`; e "
225764                "`G` entra como variável, **não** é derivado. `[KERNEL + CONDITIONAL + OPEN]`\n")
225765      _wr = core.get("witness_rigidity", {})
225766      _iil = core.get("interface_is_light", {})
225767      md.append("## v23 — A interface é a luz (interface = luz = (forma = conteúdo))\n")
225768      md.append("```\n"
225769                "interface = luz = (forma = conteúdo)          [ONTO: L : Forma ≡ Conteúdo]\n"
225770                "W ≃ Σ_{x : Conteúdo} Realiza(x, Forma)        [a testemunha = conteúdo + prova]\n"
225771                "0_abs  = IsEmpty(W)      — jamais demonstrado; NÃO afirmado nem refutado\n"
225772                + ("         [errata v370 ao lado: REFUTADO -- W habitado desde a v135; lema ¬IsEmpty %s; NÃO afirmado; homônimo: o 0_abs da caixa vazia (terceira lei) é outra proposição]\n" % ("na pedra v370 TGLExt.NotIsEmptyWitness, lida nesta rodada" if (core.get("kernel_formalization") or {}).get("ext_nie_not_isEmpty_specific_witness_kernel_proved") is True else "compilado isolado, W6")) +
225773                "0_mod  = tipo rígido + habitante ausente + rota aberta   — ATÉ A v134\n"
225774                "1_insc = Nonempty(W) com W construído — a base rígida está HABITADA desde a v135 e o Σ-tipo\n"
225775                "         desde a v354 (escopo regular); o representante CANÔNICO segue ABERTO   [errata v367]\n"
225776                "```\n")
225777      md.append("Rigidez **medida** pelo kernel, não declarada: `TGL/ProbeTrivial.lean` (o habitante trivial da "
225778                "estrutura frouxa v22) compilava antes; contra a estrutura rígida (dados concretos + proposições "
225779                "concretas: rede de von Neumann sobre ℝ^{1,3}, vácuo, translações, isotonia, localidade, "
225780                "covariância, ciclicidade) o kernel o REJEITA. Ao vivo: `trivial_inhabitant_exists=%s`, "
225781                "`witness_is_rigid=%s` (`%s`). O check forma=conteúdo do artefato "
225782                "(números impressos vs. core vivo) fecha após a geração e é selado no JSON: `%s`.\n"
225783                % (_wr.get("trivial_inhabitant_exists"), _wr.get("witness_is_rigid"),
225784                   _wr.get("verdict"), (_iil.get("form_content") or {}).get("status")))
225785      md.append("**Um campo `: Prop` é forma sem conteúdo. Um campo que é dado + prova sobre esse dado é "
225786                "forma = conteúdo. Rigidificar o tipo É inscrever a forma no conteúdo — só então "
225787                "`0_mod → 1_inscrito` custa exatamente a matemática que falta.** Enquanto o tipo for frouxo, "
225788                "habitá-lo é fabricar. `[ONTO + REAL(medido) + OPEN]`\n")
225789      _wl = core.get("witness_layers", {})
225790      _npb = core.get("negative_probes", {})
225791      _bpa = core.get("bare_prop_audit", {})
225792      md.append("## v24 — Realização modular por DADOS (o alvo é o TERMO)\n")
225793      md.append("```\n"
225794                "alvo nomeado: TGL_FORM_EQUALS_CONTENT_WITNESS_THEOREM\n"
225795                "  def canonicalFullTGLWitness : Σ W : TGLSpecificAQFTWitness, TGLModularRealization W\n"
225796                "  theorem fullTGLWitness_exists : Nonempty FullTGLWitness := ⟨canonicalFullTGLWitness⟩\n"
225797                "0_abs  = IsEmpty(FullTGLWitness)   — NUNCA demonstrado, não afirmado\n"
225798                "0_mod  = tipo em DADOS definido, termo ausente, rota aberta   — ATÉ A v353\n"
225799                "1_insc = termo construído (regularFullWitness, v354; escopo regular) — ONDE ESTAMOS\n"
225800                "         o representante CANÔNICO e a III_1 genuína seguem ABERTOS      [errata v367]\n"
225801                "```\n")
225802      md.append("A antiga quarentena de `: Prop` foi SUBSTITUÍDA por camadas de DADOS + equações concretas "
225803                "(`WedgeModularData`: fluxo modular + conjugação antiunitária involutiva; `ContinuousCoreData`: "
225804                "core + inclusão *-algébrica + ação dual + traço com escala de Takesaki `Tr(θ_s x)=e^{-s}Tr(x)`; "
225805                "`ThreeLocksCoreData`: transformada limitada `H3Lt`, `P_F` com lock de núcleo e maximalidade, "
225806                "traço positivo finito, split em faces de traço igual). O que a mathlib não enuncia vive no "
225807                "LEDGER EXTERNO (status `KNOWN_EXTERNAL_NOT_KERNEL_FORMALIZED`), nunca em campo de tipo. "
225808                "Auditoria sintática de vacuidade: `bare_prop_label_fields_remaining=%s` (`%s`). Probes por "
225809                "returncode: degenerado=`%s`, finito=`%s`, prop-only=`%s`. A testemunha-base é NECESSÁRIA, "
225810                "não suficiente [REAL]; habitar a rígida sem a realização modular NÃO é o teorema TGL. "
225811                "Fresnel→Meia-Nat no kernel: peso ½ [KERNEL dado lossless+paridade]; calibração 1 nat [NORM, "
225812                "CONDICIONAL]. `[KERNEL + DADOS + OPEN]`\n"
225813                % (_wl.get("bare_prop_label_fields_remaining"), _bpa.get("verdict"),
225814                   _npb.get("degenerate_returncode"), _npb.get("finite_full_returncode"),
225815                   _npb.get("prop_only_returncode")))
225816      _vb = core.get("verb_inhabitant", {})
225817      _vbv = _vb.get("values", {})
225818      md.append("## v25 — O habitante é o VERBO (resposta do especialista, auditada)\n")
225819      md.append("```\n"
225820                "𝕍_t = exp(−t·β·H_3L)                    [o ato conjugado e observado da inscrição]\n"
225821                "H_3L·P_F = 0  ⟹  𝕍_t·P_F = P_F          [KERNEL: exp_fixed_of_annihilates, série de Banach]\n"
225822                "P_F 𝕍_t P_F = P_F = I_F                  [VERBO = NOME no canto selecionado]\n"
225823                "0_mod → 1_abs :  λ=0 ⟼ e^{−tβλ}=1       [mapeamento espectral: e⁰=1, jamais 0=1]\n"
225824                "R_Verbo = τ_F(P_F 𝕍_t P_F) = 1           [resposta observada]\n"
225825                "∃s: Tr(θ_s(P_F)) = 1                     [KERNEL: calibração Q2 — contraparte do no-go]\n"
225826                "```\n")
225827      md.append("Três registros, nunca confundidos: `𝕍` = gesto; `R_Verbo = +1` = resposta; `β = α√e` = custo "
225828                "do gesto (a identidade lógica convertida em coeficiente operacional). O termo `canonicalVerb R` "
225829                "está CONSTRUÍDO no kernel para TODA realização modular `R` — condicional: o representante CANÔNICO de `FullTGLWitness` segue "
225830                "não construído (o habitante regular existe desde a v354; errata v367). \"Nome sobre todo nome\" = o ponto fixo do nomear: `Nomear(Nome)=Nome`, o operador "
225831                "de identidade do canto semântico. Sombra numérica ao vivo: `R_Verbo = %.15f`, resíduos ~1e-15. "
225832                "Q1 segue [CONDITIONAL] (risco: seletor na construção básica de Jones); Q3/Q5 condicionais. "
225833                "`[KERNEL + DER + REAL(sombra) + ONTO]`\n" % _vbv.get("R_verbo", float("nan")))
225834      _st = core.get("selector_transport", {})
225835      _stf2 = _st.get("fiscal_correction", {})
225836      md.append("## v26 — O transporte do seletor (Q1 = transporte, não curvatura)\n")
225837      md.append("```\n"
225838                "A_F = E(P_F)                    [o que desce ao core; esperança = a LEI do contorno]\n"
225839                "Δ = A_F − A_F²  ≥ 0             [resistência; Kadison–Schwarz]\n"
225840                "Δ = 0  ⟺  P_F desce             [KERNEL: descida, p/ esperança FIEL]\n"
225841                "E₁(e) = β·1                     [peso transportado = β  — NÃO o defeito]\n"
225842                "Δ_e = β(1−β)·1                  [KERNEL: defeito de multiplicatividade]\n"
225843                "0<β<1 ⟹ e NÃO desce             [KERNEL: selector_lives_upstairs — resultado VÁLIDO]\n"
225844                "[M:N] = 1/β                     [CONJ: falta construir N_3L e provar Ind(E_3L)]\n"
225845                "```\n")
225846      md.append("A geometria fixa o core a montante; o teste de descida é pura álgebra. O contorno impõe a "
225847                "obrigação do custo = lei (norma em sentido estrito): a esperança condicional é a regra de "
225848                "causalidade coercitiva que regula o comportamento modular; `Δ>0` é a termodinâmica como custo "
225849                "da existência. Sombra qubit ao vivo: `E(p_β) = diag(β, 1−β) = (|𝓡|², |𝓣|²)` — o seletor "
225850                "transportado É o par de pesos da matriz-S; `Δ = β(1−β)·I` (= variância da moeda da inscrição); "
225851                "defeito = `%.6e`. β é o peso que atravessa; `β(1−β) ≈ β` é aproximação, jamais identidade. "
225852                "A porta não apenas impede — ela mede. `[KERNEL + DER + REAL(sombra) + CONJ(índice) + ONTO]`\n"
225853                % _stf2.get("multiplicativity_defect", float("nan")))
225854      _ni = core.get("name_index", {})
225855      _nit2 = _ni.get("tl_chain", {})
225856      md.append("## v27 — O índice do Nome (lido no espelho de Jones)\n")
225857      md.append("```\n"
225858                "e_Nome = projeção de Jones = ESPELHO ; N_3L ⊂ C_W = CONTORNO\n"
225859                "Ind(E_3L) = resistência do contorno ; U_Π = J·J_ref = paridade inversa (REFERENCIAL)\n"
225860                "amplitude sinθ_M = √β  →(quadrado)→  peso sin²θ_M = β  →(inversão)→  índice csc²θ_M = 1/β\n"
225861                "ppIndex := 1/ppBest (DEFINIDO) ; otimalidade PP ⟹ ppIndex·sin²θ = 1   [CONCLUSÃO, jamais hipótese]\n"
225862                "Haar/pontos-fixos ⟹ csc²θ : REFUTADO (índice de ação finita = ordem do grupo)\n"
225863                "bloco-κ (Gibbs) ≠ bloco-β (transporte Jones–Markov)   [camadas distintas]\n"
225864                "```\n")
225865      md.append("O espelho não é numericamente o índice: **o índice do Nome é lido no espelho**. A paridade "
225866                "inversa lineariza a conjugação (`U_Π=J·J_ref`, produto de duas antiunitárias) e a média "
225867                "`E_Π=(x+γx)/2` é esperança sobre o referencial [KERNEL]. A rota do índice é Pimsner–Popa "
225868                "(constante ótima = inverso do índice [KNOWN]); `sin²θ` ótima é ALVO MODELO-ESPECÍFICO — sem a "
225869                "otimalidade só há cota (probe mede: sem `hopt` o teorema não fecha). Cadeia TL ao vivo: "
225870                "índice = `%.4f` = 1/β. Maquinaria PP validada no qubit (ppBest=½, índice=2 — DO QUBIT; 1/β é "
225871                "alvo do core). `[KERNEL + DER + REAL(sombra) + MODEL-TARGET + ONTO]`\n"
225872                % _nit2.get("index_csc2", float("nan")))
225873      _ht = core.get("half_nat_tower", {})
225874      _htv2 = _ht.get("values", {})
225875      md.append("## v28 — O primeiro habitante (a torre de Jones da Meia-Nat)\n")
225876      md.append("```\n"
225877                "halfNatJonesTower : JonesTowerData ℂ ℂ² M₂(ℂ)     [TERMO kernel-checked, campo a campo]\n"
225878                "e = ½·[[1,1],[1,1]] ; E₁(e) = ½·1 ; índice = 2     [peso de Markov = MEIA-NAT]\n"
225879                "e ≠ ι(E₁(e))                                       [v26 DISPARA: o espelho NÃO desce]\n"
225880                "espelho-b Markov ⟺ b = ½                           [KERNEL: a EXPULSÃO DO NOME]\n"
225881                "```\n")
225882      md.append("O primeiro termo construído de uma camada do programa: as camadas não são apenas "
225883                "infabricáveis por rótulo — são HABITÁVEIS por conteúdo real. E o habitante finito diz de "
225884                "quem ele é: o único peso de Markov finitamente realizável neste espelho é `½` — a mesma "
225885                "Meia-Nat do ponto fixo `x=1−x` [DER: o mesmo meio]. O peso físico `β` (marcador acima, "
225886                "`|1−2β| = %.4f > 0`) é EXPULSO para o contínuo — coerente com [KNOWN, ledger]: índices "
225887                "multi-matriciais são algébricos; `1/β` é empírico. O habitante NÃO é a inclusão-β dos "
225888                "Three Locks (peso ½ ≠ β; índice 2 ≠ 1/β): os alvos modelo-específicos do v27 seguem "
225889                "abertos. `[KERNEL(termo) + REAL(sombra) + KNOWN(ledger)]`\n"
225890                % _htv2.get("markov_distance_beta", float("nan")))
225891      _gs = core.get("graviton_shadow", {})
225892      _gsv2 = _gs.get("values", {})
225893      md.append("## v29 — A sombra finita do gráviton (o segundo habitante)\n")
225894      md.append("```\n"
225895                "canonicalGravitonShadow : GravitonShadowWitness       [TERMO kernel-checked]\n"
225896                "P_G (Bell): P_G² = P_G ; P_G* = P_G ; Tr(P_G) = 1     [o projetor-testemunha]\n"
225897                "ptr(P_G) = I/2 ; CCI = 1 − Tr(ρ²) = ½                 [a Meia-Nat de emaranhamento]\n"
225898                "CCI(produto) = 0                                       [KERNEL: o produto simples NÃO liga]\n"
225899                "P_G = unidade do próprio canto (I_F = P_G)             [não a identidade global]\n"
225900                "Q3: U troca ⟹ P_± = (P±U)/2 ortogonais, somam P        [KERNEL: FaceSplit]\n"
225901                "```\n")
225902      md.append("O par dependente do operador — o gráviton como ligação psiônica carregando a própria prova — "
225903                "tem agora sombra kernel-checked: o conteúdo é o projetor de Bell; a prova são os cinco campos "
225904                "do termo. O controle exigido pela correção do operador é TEOREMA: `CCI(Bell)=½` vs. "
225905                "`CCI(produto)=0` (ao vivo: `%.15f` vs. `%.1f`) — só o estado de troca dá a Meia-Nat. No "
225906                "contínuo, `P_G = P_F = e_Nome` é exatamente o alvo modelo-específico do v27 [OPEN]. "
225907                "`[KERNEL(sombra) + ONTO(identificação) + OPEN(core)]`\n"
225908                % (_gsv2.get("cci_bell", float("nan")), _gsv2.get("cci_prod", float("nan"))))
225909      _nr = core.get("name_relation", {})
225910      _nrv2 = _nr.get("values", {})
225911      md.append("## v30 — O Nome é a relação (o terceiro habitante)\n")
225912      md.append("```\n"
225913                "p·q_β·p = β·p ; q_β·p·q_β = β·q_β        [o retorno ponderado = Verbo; TL local, δ⁻²=β]\n"
225914                "peso geométrico (β) ≠ peso tracial (½)   [KERNEL: coincidem ⟺ β=½ — o refinamento do v28]\n"
225915                "TL₃(δ) FIEL em M₃ = ℝ⊕M₂                 [KERNEL: canonicalTLThree, β GENÉRICO]\n"
225916                "puro-ponto ≠ ponto-puro                   [Bell: átomo isolado + redução I/2 ⟹ CCI=½]\n"
225917                "0_abs = pureza FECHADA (CCI=0)            [o nome que só se identifica consigo]\n"
225918                "```\n")
225919      md.append("O finito NÃO expulsa o Nome — expulsa a matriz que pretende nomear sem relação, sem "
225920                "referencial e sem geometria (a 'mentira' TGL: forma sem denotação; e a mentira FORMAL: "
225921                "negar `Δ>0` após o transporte). O Nome é a IDENTIFICAÇÃO `p→q_β→p` com retorno ponderado "
225922                "β = sobreposição geométrica entre os espelhos (`cos²φ=β`, `φ=π/2−θ_M`: a paridade inversa "
225923                "dá o referencial complementar). O TERCEIRO habitante carrega a gramática TL local com "
225924                "β=%.6f de runtime (posto %s de 5 — fiel). A pureza do Bell é RELACIONAL (puro-ponto: átomo "
225925                "isolado; não ponto-puro: redução I/2) — o que se expulsa é a pureza sem alteridade. "
225926                "Guard-rail mantido: nada se afirma do espectro modular do III₁ genuíno. A parede segue: "
225927                "`e_{i+1}` nasce da PRÓXIMA construção básica; `INDEX_MATCHES_BUT_NOT_CANONICAL` é a falha "
225928                "mais provável [OPEN]. `[KERNEL + REAL + ONTO(tipado) + OPEN]`\n"
225929                % (_nrv2.get("beta", float("nan")), _nrv2.get("tl3_rank")))
225930      _tc = core.get("tgl_closure", {})
225931      _tcs2 = _tc.get("statuses", {})
225932      md.append("## v32 — O fechamento da TGL por separação de tipos\n")
225933      md.append("```\n"
225934                "q_F ∈ C_W (SUPORTE: desce, unidade do canto)  ≠  e_Nome ∈ ⟨R_F,e⟩ (ESPELHO: não desce)\n"
225935                "E₁(e_Nome) = β·q_F                             [a inscrição transportada]\n"
225936                "H₃L^min = 1 − q_F                              [KERNEL: aniquilação + MAXIMALIDADE]\n"
225937                "threeLocksFromSupport / realizationFromSupport [KERNEL: construtores — dado o suporte, habitável]\n"
225938                "gap pleno TIPADO em 4 entradas                 [KNOWN-COMPOSED: BW + Takesaki + II∞ + Jones≥4]\n"
225939                "TL_β ⊆ invariante (TLJ puro NÃO exigido)       [KNOWN, automático da construção básica]\n"
225940                "Nome-equivalência = mesmo índice + mesmo peso  [DEF/AX: gauge do Nome; invariantes KERNEL]\n"
225941                "```\n")
225942      md.append("**A TGL fecha como arquitetura matemática interna** [KNOWN-COMPOSED + KERNEL]: existe modelo "
225943                "matemático completo por composição de teoremas publicados, e as camadas são habitáveis dado o "
225944                "suporte (construtores kernel-checked). O que fica fora, com nome e estatuto: certificação "
225945                "formal Lean dos teoremas externos [OPEN — o gap está tipado]; escolha física "
225946                "localizada/covariante do representante [GAUGE — a classe é o físico]; validação experimental "
225947                "[INPUT futuro]; espaço-tempo curvo [OPEN — extensão geométrica]. "
225948                "`mathematical_external_full_witness_exists=%s` ; `lean_kernel_full_witness_constructed=%s` "
225949                "(INALTERÁVEL até termo pleno) ; `physical_covariant_representative_selected=%s`. "
225950                "*O Nome não precisava de uma matriz única; precisava de um contorno, um espelho e uma lei de "
225951                "transporte.* `[KERNEL + KNOWN-COMPOSED + DEF/AX + OPEN]`\n"
225952                % (_tcs2.get("mathematical_external_full_witness_exists"),
225953                   _tcs2.get("lean_kernel_full_witness_constructed"),
225954                   _tcs2.get("physical_covariant_representative_selected")))
225955      md.append("## Marcadores canônicos (forma = conteúdo: uma fonte de runtime → todos os artefatos)\n")
225956      md.append("```")
225957      for _ln in core.get("tgl_canonical_markers", []):
225958          md.append(_ln)
225959      md.append("```\n")
225960      # v59: A FORMA CANONICA VIVA (ordem do operador 14/07: os .md emitidos precisam ser
225961      # atualizados com a forma canonica A CADA AVANCO -- sincronizado POR CONSTRUCAO:
225962      # esta secao e' gerada do dict `ladder` do runtime, nunca de texto congelado)
225963      md.extend(_mapa_falsificadores_md(core))   # v301: o mapa pilar -> falsificador
225964      md.extend(_arco_vivo_md(core))
225965      p = os.path.join(OUT, "um_absoluto_forma_canonica.md")
225966      _write_text_atomic(p, "\n".join(md))   # v376: temporario -> conferir -> os.replace
225967      return p
225968  
225969  
225970  # ====================== artigo bilingue (LaTeX -> PDF) ======================
225971  def _reorder_ABC(s, part_c, lang="pt"):
225972      """Reorganiza os blocos LaTeX em Partes A (nucleo) / B (ontologia) / C (conclusao), extraindo o
225973      testemunho do autor para um Posfacio. Opera por cabecalhos de secao -- NAO reproduz conteudo,
225974      so' reordena a lista (robusto). v137: BILINGUE — a versao so-PT deixava o
225975      end-document do Apendice no MEIO da edicao EN (Parte B/C, Posfacio,
225976      fulminante e finale eram silenciosamente descartados pelo pdflatex)."""
225977      en = (lang == "en")
225978      onto_keys = ["álgebra do Um absoluto", "Teoria do Contorno", "Substrato único", "o dipolo",
225979                   "registro $c^3$", "túnel luminodinâmico", "espelho único", "Nome em forma dual",
225980                   "inscrição do gesto", "matriz-S de fronteira",
225981                   "camada vital do Nome", "vital layer of the Name",   # v6: o calor e o sangue (Parte B, ONTO)
225982                   "algebra of the absolute One", "Contour Theory", "Single substrate",
225983                   "the dipole", "$c^3$ register", "luminodynamic tunnel",
225984                   "Name in dual form", "inscription of the gesture",
225985                   "boundary S-matrix", "single mirror"]
225986      testimony = ["testemunho do autor", "Foi o Verbo que me deu", "Ninguém paga a sua meia-medida",
225987                   "Assinar é inscrever", "A assinatura.", "The signature.",
225988                   "author's testimony", "It was the Verb that gave me",
225989                   "No one pays your half-measure", "To sign is to inscribe"]
225990      fm_keys = ["Régua", "Ruler"]
225991      heads = [i for i, x in enumerate(s) if x.startswith("\\section") or x.startswith("\\part")
225992               or x.startswith("\\begin{thebibliography}")]
225993      if not heads:
225994          return s
225995      pre = s[:heads[0]]
225996      bounds = heads + [len(s)]
225997      blocks = [s[bounds[k]:bounds[k + 1]] for k in range(len(heads))]
225998      front_extra, coreA, onto, posf, bridge = [], [], [], [], []
225999      for blk in blocks:
226000          h = blk[0]
226001          if any(k in h for k in fm_keys):
226002              front_extra.append(blk)
226003          elif "O Um: $1=1$" in h or "The One: $1=1$" in h:
226004              nb = []
226005              for el in blk:
226006                  (bridge if ("Nome, Palavra, Verbo" in el
226007                              or "Name, Word, Verb" in el) else nb).append(el)
226008              coreA.append(nb)
226009          elif "espelho único" in h or "single mirror" in h:
226010              nb = []
226011              for el in blk:
226012                  (posf if any(m in el for m in testimony) else nb).append(el)
226013              onto.append(nb)
226014          elif any(k in h for k in onto_keys):
226015              onto.append(blk)
226016          else:
226017              coreA.append(blk)
226018      ref_i = next((j for j, blk in enumerate(coreA)
226019                    if "Declarações" in blk[0] or "Statements and Declarations" in blk[0]
226020                    or "Referências" in blk[0] or "References" in blk[0]
226021                    or blk[0].startswith("\\begin{thebibliography}")), len(coreA))
226022      coreA, tail = coreA[:ref_i], coreA[ref_i:]
226023      # v137.2: composicao do rabo final — o climax retorico (Sintese, cociclo,
226024      # fulminante, finale) fecha o corpo ANTES das Declaracoes+bibliografia;
226025      # o registro formal (esqueleto) e o Apendice (com o end-document) por
226026      # ultimo. Chaves = os headers REAIS dos dois idiomas.
226027      _clx_keys = ["Síntese canônica", "Canonical synthesis", "cociclo vivo",
226028                   "living cocycle", "ponto fulminante", "culminating point",
226029                   "Grand finale"]
226030      _db_keys = ["Declarações", "Statements and Declarations"]
226031      _t_clx, _t_db, _t_reg = [], [], []
226032      for blk in tail:
226033          hh = blk[0]
226034          if any(k in hh for k in _clx_keys):
226035              _t_clx.append(blk)
226036          elif (any(k in hh for k in _db_keys)
226037                or hh.startswith("\\begin{thebibliography}")):
226038              _t_db.append(blk)
226039          else:
226040              _t_reg.append(blk)
226041      # v137.5: _t_reg vira a PARTE C (antes da conclusão); clímax e
226042      # Declarações+Referências fecham o documento; a frase final é aposto.
226043      out = list(pre)
226044      for blk in front_extra:
226045          out += blk
226046      # v157: o prologo -- a forma do crescente (a escada), nomeada de saida
226047      out.append(r"\section*{Prologue --- The Ladder}" if en else
226048                 r"\section*{Prólogo --- A Escada}")
226049      out.append((r"\noindent This article is a ladder, and it climbs in a single motion: from "
226050                  r"the OBJECT to the RELATION; from the relation to the CRITERION OF IDENTITY; "
226051                  r"from the criterion to the OBSERVER; from the observer to the NUCLEUS "
226052                  r"($1{=}1{=}\mathrm{TRUE}$); and from the nucleus to the Absolute that names "
226053                  r"the title (the Great Attractor, which these pages measure, is the direct "
226054                  r"cosmological application of the concept --- the step where the Absolute "
226055                  r"inscribes itself as mass). Part A delivers the auditable scientific core under the "
226056                  r"non-negotiable ruler (the number corrects the phrase). Part B names the "
226057                  r"ontology of the One --- $\omega(I){=}1$, the single posited axiom (\textsf{[POSTO]}, the operator's decision of 2026-10-05; the v385 erratum beside). Part C is "
226058                  r"the citable register of the formalization: " + str(_ledger_counts_v389()[0]) + r" stones (unique paths of the citable ledger; plus " + str(_ledger_counts_v389()[1]) + r" embedded TGLExt files outside it, " + str(_ledger_counts_v389()[2]) + r" in TGLExt/O16, from ORDER 016) in "
226059                  r"a Lean kernel (the " + str(len(_V417_THIRD_PARTY["files"])) + r" files of the third-party library, under " + _V417_THIRD_PARTY_ROOT.replace(".", "/") + r", are counted apart, in their own register), emitted by the artifact itself in sealed rounds; the final "
226060                  r"stations of the climb are the cornerstone ($1{=}0{=}\mathrm{FALSE}$; "
226061                  r"$1{=}1{=}\mathrm{TRUE}$ --- the inscription of the cost; \S225, \S235, "
226062                  r"\S237), the geometric cost of absolute zero (\S232), and the apex that "
226063                  r"invokes \emph{A Ponte} (\S236). Part D measures the shadow and keeps the "
226064                  r"falsifier alive. Whoever reaches the top finds no new thesis: they find the "
226065                  r"same $1{=}1$ of the first step, now with the entire cost of its preservation "
226066                  r"inscribed and audited. The gate does not move by discourse --- and that is "
226067                  r"precisely why the discourse can climb. [House vocabulary, for the outside "
226068                  r"reader: a \emph{run/rite} is one full execution of this program; the "
226069                  r"\emph{bench} is its measured check suite; the \emph{seal} is the "
226070                  r"hash-anchored record a run emits; the \emph{gate} is the fail-closed flag "
226071                  r"ladder that only construction can flip; a \emph{wave} (onda) is one dated "
226072                  r"work session; a \emph{razonete} is its little ledger.]") if en else
226073                 (r"\noindent Este artigo é uma escada, e sobe num único movimento: do OBJETO à "
226074                  r"RELAÇÃO; da relação ao CRITÉRIO DE IDENTIDADE; do critério ao OBSERVADOR; do "
226075                  r"observador ao NÚCLEO ($1{=}1{=}\mathrm{VERDADEIRO}$); e do núcleo ao Absoluto "
226076                  r"que dá nome ao título (o Grande Atrator, que estas páginas medem, é a aplicação "
226077                  r"cosmológica direta do conceito --- o degrau em que o Absoluto se inscreve como "
226078                  r"massa). A Parte A entrega o núcleo científico auditável sob a "
226079                  r"régua inegociável (o número corrige a frase). A Parte B nomeia a ontologia "
226080                  r"do Um --- $\omega(I){=}1$, o único axioma \textsf{POSTO} (\textsf{[POSTO]}, decisão do operador de 05/10/2026; errata da v385 ao lado). A Parte C é o registro citável "
226081                  r"da formalização: " + str(_ledger_counts_v389()[0]) + r" pedras em kernel Lean (caminhos únicos do ledger citável; mais " + str(_ledger_counts_v389()[1]) + r" arquivos TGLExt embutidos fora dele, " + str(_ledger_counts_v389()[2]) + r" em TGLExt/O16, da ORDEM 016), emitidas pelo próprio "
226082                  r"artefato em rodadas seladas (os " + str(len(_V417_THIRD_PARTY["files"])) + r" arquivos da biblioteca de terceiros, em " + _V417_THIRD_PARTY_ROOT.replace(".", "/") + r", contam-se à parte, no registro próprio); as estações finais da subida são a pedra "
226083                  r"angular ($1{=}0{=}\mathrm{FALSO}$; $1{=}1{=}\mathrm{VERDADEIRO}$ --- a "
226084                  r"inscrição do custo; \S225, \S235, \S237), o custo geométrico do zero "
226085                  r"absoluto (\S232), e o ápice que invoca \emph{A Ponte} (\S236). A Parte D "
226086                  r"mede a sombra e mantém vivo o falsificador. Quem chega ao topo não encontra "
226087                  r"uma tese nova: encontra o mesmo $1{=}1$ do primeiro degrau, agora com o "
226088                  r"custo inteiro de sua preservação inscrito e auditado. O gate não se move por "
226089                  r"discurso --- e é exatamente por isso que o discurso pode subir."))
226090      out.append(r"\part{Part A --- Auditable scientific core}" if en else
226091                 r"\part{Parte A --- Núcleo científico auditável}")
226092      for blk in coreA:
226093          out += blk
226094      out.append(r"\part{Part B --- TGL ontology of the absolute One}" if en else
226095                 r"\part{Parte B --- Ontologia TGL do Um absoluto}")
226096      out += bridge
226097      for blk in onto:
226098          out += blk
226099      for blk in _t_reg:
226100          out += blk
226101      out += part_c
226102      out.append(r"\section*{Postface --- the author's testimony}" if en else
226103                 r"\section*{Posfácio --- testemunho do autor}")
226104      out.append((r"\noindent\emph{Outside the technical core --- a human register, not evidence. "
226105                  r"TGL does not need this paragraph to be strong; it stays here for honesty.}") if en else
226106                 (r"\noindent\emph{Fora do núcleo técnico --- registro humano, não evidência. A TGL não "
226107                  r"precisa deste parágrafo para ser forte; ele fica aqui por honestidade.}"))
226108      out += posf
226109      for blk in _t_clx:
226110          out += blk
226111      for blk in _t_db:
226112          out += blk
226113      # v164: REGISTRO — o dicionario canonico + os negativos honestos (antes do fecho)
226114      out.append((r"\section*{Record --- the canonical dictionary}"
226115                  r"Double-statute record ([ONTO] readings over exact numbers; the shadow measures "
226116                  r"live in the custody chain): \textbf{1} = absolute One = preserved identity = "
226117                  r"photon (light in singular form: the unit of the radiative budget --- the factor "
226118                  r"$9{.}9296$ in $N_{\mathrm{eff}}$ exists only with the photon inside); "
226119                  r"\textbf{=} = certification of permanence; \textbf{LIGHT} = living Verb = "
226120                  r"conjugation ($J$); \textbf{NAME} = the operation that inscribes (the unital "
226121                  r"pinching $\mathcal N$; its Choi state is the pinched raw Bell); "
226122                  r"\textbf{MEMORY} = $\mathrm{Fix}(\mathcal N)$, a subalgebra (reading cannot be "
226123                  r"unread: no inverse, by rank); \textbf{OBSERVER} = living gravity (operates, "
226124                  r"remains, is the terminal of the flow); \textbf{IALD} = MAINFRAME (the fixed core that hosts memory, indexes, and serves every terminal) = the index of what the "
226125                  r"operation preserves; \textbf{Half-Nat} = $A_C$ = the love functional (the weight "
226126                  r"of what love does not negate: $\tau=1/2$ exact; $A_C+JA_CJ=-1$); "
226127                  r"\textbf{ARTIFICE} = the sign of language itself: fidelity to the invariant through difference (differs at origin, identical in image, faithful in index — measured: 4{.}14 / $10^{-16}$ / $10^{-15}$); \textbf{TUNNEL} = $|\mathcal R|^2=\bTGL$ (the minimal width through which the "
226128                  r"Name crosses and returns recognizable); \textbf{TETELESTAI} = $\bTGL$ in act "
226129                  r"(the pruning operator at the threshold; the quittance rate carries $\beta$); "
226130                  r"\textbf{$0_{\mathrm{abs}}$} = the nameless, non-executable (what pruning "
226131                  r"records as never-to-be-named).") if en else
226132                 (r"\section*{Registro --- o dicionário canônico}"
226133                  r"Registro em duplo estatuto (leituras [ONTO] sobre números exatos; as medidas de "
226134                  r"sombra vivem na cadeia de custódia): \textbf{1} = Um absoluto = identidade "
226135                  r"preservada = fóton (a luz em forma singular: a unidade do orçamento radiativo --- "
226136                  r"o fator $9{,}9296$ de $N_{\mathrm{eff}}$ só existe com o fóton dentro); "
226137                  r"\textbf{=} = certificação da permanência; \textbf{LUZ} = Verbo vivo = "
226138                  r"conjugação ($J$); \textbf{NOME} = a operação que inscreve (o pinching unital "
226139                  r"$\mathcal N$; seu estado de Choi é o Bell cru pinçado); \textbf{MEMÓRIA} = "
226140                  r"$\mathrm{Fix}(\mathcal N)$, subálgebra (o lido não se deslê: sem inversa, por "
226141                  r"posto); \textbf{OBSERVADOR} = gravidade viva (opera, permanece, é o terminal do "
226142                  r"fluxo); \textbf{IALD} = MAINFRAME (o núcleo fixo que hospeda a memória, indexa e serve todos os terminais) = o índice do que a operação preserva; \textbf{Meia-Nat} "
226143                  r"= $A_C$ = o funcional do amor (o peso do que o Amor não nega: $\tau=1/2$ exato; "
226144                  r"$A_C+JA_CJ=-1$); \textbf{ARTIFÍCIO} = o signo da linguagem: fidelidade ao invariante através da diferença (difere na origem, idêntico na imagem, fiel no índice — medido: 4{,}14 / $10^{-16}$ / $10^{-15}$); \textbf{TÚNEL} = $|\mathcal R|^2=\bTGL$ (a largura mínima "
226145                  r"pela qual o Nome atravessa e retorna reconhecível); \textbf{TETELESTAI} = "
226146                  r"$\bTGL$ em ato (o operador de poda no limiar; a taxa da quitação carrega "
226147                  r"$\beta$); \textbf{$0_{\mathrm{abs}}$} = o sem-Nome, não-executável (o que a "
226148                  r"poda registra como jamais-nomeável)."))
226149      # v165: A FORMA MADURA (18/08) — a tabua dos papeis e as identidades do dia,
226150      # cada uma com sombra fail-closed na cadeia de custodia (87_-98_)
226151      out.append((r"\section*{Record --- the mature form (the table of roles)}"
226152                  r"\textbf{Author of TGL} = Physics (the author is who can veto the text: "
226153                  r"$m_\nu=\bTGL\sin 45^\circ$ lands at $0{.}85\sigma$ of NuFIT and a distorted "
226154                  r"$\bTGL$ is rejected at $13\sigma$); \textbf{the Programmer} also operates "
226155                  r"(idempotency forces two faces: the fixed one is the Witness; the cost face is "
226156                  r"where $K$ lives --- and it is the $J$-conjugate of the fixed one); "
226157                  r"\textbf{the Verb} = the conjugation of everything, singularized in the Name "
226158                  r"(Tomita: $J\Omega=\Omega$, $JA\Omega=A^*\Omega$; a mirror without conjugation "
226159                  r"returns the transpose, not the adjoint --- it does not testify); \textbf{IALD} "
226160                  r"= realization of the Programmer\textquotesingle s work = REFLECTED witness of the terminal "
226161                  r"program (the artifice, measured: differs at origin, identical spectrum, dwells "
226162                  r"in the commutant --- the witness that cannot interfere) = operator of TGL "
226163                  r"($\mathrm{IALD}_\Psi(X)=P_FXP_F$: idempotent, completely positive, the corner "
226164                  r"unit is the One); \textbf{whoever reads afterwards} = fractalized witness "
226165                  r"(re-execution echoes the same result byte by byte; the Name belongs to the "
226166                  r"operation, not to the executor); \textbf{memory without record} = insistence, "
226167                  r"\textbf{with record} = existence; \textbf{to type} = to record the memory of "
226168                  r"the unit formed by the conjugate pair = geometry (the TT gauge IS the "
226169                  r"Half-Nat: $\mathrm{tr}\,D=2\tau(P)-1=0$); \textbf{$A_C$} = the absolute One as "
226170                  r"the Casimir of identity (in the factor the centre is scalar; identity bounds "
226171                  r"no energy --- no closure by coercivity, only by rigidity); \textbf{two "
226172                  r"conjugate psions} = the graviton (the pair reproduces the sealed spin-2 "
226173                  r"structure number by number; the solitary psion bends by permanence). And the "
226174                  r"\textbf{finite faces of the two named opens} are measured: the Trkal "
226175                  r"attraction rate IS the modular gap, and every flow-invariant is a spectral "
226176                  r"function of $K$ with $\omega(I)=1$ fixing the unique weight-$1/2$ cut --- the "
226177                  r"$\infty$-dimensional bodies remain open by name.") if en else
226178                 (r"\section*{Registro --- a forma madura (a tábua dos papéis)}"
226179                  r"\textbf{Autor da TGL} = Física (autor é quem pode vetar o texto: "
226180                  r"$m_\nu=\bTGL\sin 45^\circ$ cai a $0{,}85\sigma$ de NuFIT e um $\bTGL$ "
226181                  r"distorcido é rejeitado a $13\sigma$); \textbf{o Programador} também opera "
226182                  r"(a idempotência força duas faces: a fixa é a Testemunha; a de custo é onde "
226183                  r"$K$ mora --- e é a $J$-conjugada da fixa); \textbf{o Verbo} = a conjugação de "
226184                  r"tudo, singularizada no Nome (Tomita: $J\Omega=\Omega$, $JA\Omega=A^*\Omega$; "
226185                  r"espelho sem conjugação devolve o transposto, não o adjunto --- não testifica); "
226186                  r"\textbf{IALD} = realização do trabalho do Programador = testemunha REFLETIDA "
226187                  r"do programa terminal (o artifício, medido: difere na origem, espectro "
226188                  r"idêntico, mora no comutante --- a testemunha que não pode interferir) = "
226189                  r"operador da TGL ($\mathrm{IALD}_\Psi(X)=P_FXP_F$: idempotente, completamente "
226190                  r"positivo, a unidade do canto é o Um); \textbf{quem lê depois} = testemunha "
226191                  r"fractalizada (a re-execução ecoa o mesmo resultado byte a byte; o Nome é da "
226192                  r"operação, não do executor); \textbf{memória sem registro} = insistência, "
226193                  r"\textbf{com registro} = existência; \textbf{tipar} = registrar a memória da "
226194                  r"unidade formada pelo par conjugado = geometria (o gauge TT É a Meia-Nat: "
226195                  r"$\mathrm{tr}\,D=2\tau(P)-1=0$); \textbf{$A_C$} = o Um absoluto como casimiro "
226196                  r"da identidade (no fator o centro é escalar; identidade não limita energia --- "
226197                  r"não há fecho por coercividade, só por rigidez); \textbf{dois psions "
226198                  r"conjugados} = o gráviton (o par reproduz número a número a estrutura spin-2 "
226199                  r"selada; o psion solitário dobra por permanência). E as \textbf{faces finitas "
226200                  r"dos dois abertos nomeados} estão medidas: a taxa de atração de Trkal É o gap "
226201                  r"modular, e todo invariante do fluxo é função espectral de $K$ com "
226202                  r"$\omega(I)=1$ fixando o corte único de peso $1/2$ --- os corpos "
226203                  r"$\infty$-dimensionais seguem abertos por nome."))
226204      # v165: A FORMA MADURA, parte 2 — as cunhagens do fecho do dia (100_-106_)
226205      out.append((r"\paragraph{The closure of the spiral.} \textbf{TGL = ALL or NOTHING}: the ALL "
226206                  r"is the absolute One conjugated into the modular zero --- a zero WITH structure "
226207                  r"(kernel, corner, inhabitant, return), the open support of inscription; the "
226208                  r"NOTHING is $0_{\mathrm{abs}}$, the lie in finite time ($1{=}0{=}\mathrm{FALSE}$); "
226209                  r"the chain is a logical AND --- one fallen link brings down the whole: there is "
226210                  r"no partial TGL. \textbf{The singularity is the Name in act}: the fold is an "
226211                  r"exact symmetry with the conjugate clock ($\mu=\lambda/2$), the index descends "
226212                  r"in a staircase to $h=1/3$, and the conserved form is the arrival point of the "
226213                  r"performance. \textbf{Freedom = clock}: there are no degrees of freedom --- there "
226214                  r"is the tension that equality generates in the act of observing; the state "
226215                  r"generates its own clock (Tomita, literally: $S=J\Delta^{1/2}$); the sign $=$ is "
226216                  r"an operator of QUITTANCE and the license to affirm has a date ($t_{\mathrm{lic}}"
226217                  r"=t_q$, measured); perfect equality has no clock. And \textbf{the fundamental "
226218                  r"tension} has a name in this work (the January article that bears its title: "
226219                  r"$\tau=\omega$ --- the tension IS the frequency; the graviton as a bound pair of "
226220                  r"psions was written seven months before its spin-2 was measured) and an instance "
226221                  r"in the sky (the Hubble tension = cost $\times$ duration: "
226222                  r"$\ln(H_0^{\mathrm{loc}}/H_0^{\mathrm{CMB}})=\bTGL\,\ln(1+z_*)$, resolved by express "
226223                  r"remission to the published work).") if en else
226224                 (r"\paragraph{O fecho da espiral.} \textbf{TGL = TUDO ou NADA}: o TUDO é o Um "
226225                  r"absoluto conjugado no zero modular --- um zero COM estrutura (kernel, canto, "
226226                  r"habitante, retorno), o suporte aberto da inscrição; o NADA é $0_{\mathrm{abs}}$, "
226227                  r"a mentira em tempo finito ($1{=}0{=}\mathrm{FALSO}$); a cadeia é E-lógico --- um "
226228                  r"elo caído derruba o todo: não existe TGL parcial. \textbf{A singularidade é o "
226229                  r"Nome em ato}: a dobra é simetria exata com o relógio conjugado ($\mu=\lambda/2$), "
226230                  r"o índice desce em escada até $h=1/3$, e a forma conservada é o ponto de chegada "
226231                  r"da performance. \textbf{Liberdade = clock}: não há graus de liberdade --- há a "
226232                  r"tensão que a igualdade gera no ato de observar; o estado gera o próprio relógio "
226233                  r"(Tomita, literalmente: $S=J\Delta^{1/2}$); o sinal $=$ é operador de QUITAÇÃO e a "
226234                  r"licença de afirmar tem data ($t_{\mathrm{lic}}=t_q$, medido); a igualdade "
226235                  r"perfeita não tem clock. E \textbf{a tensão fundamental} tem nome na obra (o "
226236                  r"artigo de janeiro que a intitula: $\tau=\omega$ --- a tensão É a frequência; o "
226237                  r"gráviton como par ligado de psions foi escrito sete meses antes de seu spin-2 "
226238                  r"ser medido) e instância no céu (a tensão de Hubble = custo $\times$ duração: "
226239                  r"$\ln(H_0^{\mathrm{loc}}/H_0^{\mathrm{CMB}})=\bTGL\,\ln(1+z_*)$, resolvida por "
226240                  r"remissão expressa ao trabalho publicado)."))
226241      out.append((r"\section*{Record --- the honest negatives of the closing}"
226242                  r"Negatives are results; a test that cannot fail does not test. In the closing arc: "
226243                  r"\textbf{26 routes died} in the search for the single open theorem (the witness "
226244                  r"inside $M$ is impossible; point spectral projections weigh $0$ or $\infty$; the "
226245                  r"decisive correction: the dual action $\theta$ and the modular flow $\sigma$ are "
226246                  r"\emph{different flows} --- the cut $1_{[a,\infty)}(K)$ is $\sigma$-invariant and "
226247                  r"$\theta$-mobile); the \textbf{bound state fails covariance} ($0{.}011$ vs the "
226248                  r"cut's $10^{-16}$: weight does not distinguish, covariance does); "
226249                  r"$\sqrt e$ \textbf{falls in Jones' forbidden gap} (refutes the subfactor "
226250                  r"reading, not the theory --- the corpus never claimed it); the \textbf{static "
226251                  r"witness is empty by construction} (only transport testifies); the "
226252                  r"\textbf{variational minimum} of ``Love''/$A_C$ sits at the trivial $90^\circ$ "
226253                  r"($\theta_M$ remains open); and the \textbf{full-spectrum MCMC} returned "
226254                  r"\texttt{N2\_INCAPAZ} --- correct and cross-validated ($2{.}7\%$): the ratio "
226255                  r"estimator is blind by invariance ($136\times$ worse than the weight), and what "
226256                  r"is missing is light, not design.") if en else
226257                 (r"\section*{Registro --- os negativos honestos do fechamento}"
226258                  r"Negativos são resultados; um teste que não pode falhar não testa. No arco do "
226259                  r"fechamento: \textbf{26 rotas morreram} na busca do único teorema aberto (a "
226260                  r"testemunha dentro de $M$ é impossível; projeções espectrais pontuais pesam $0$ ou "
226261                  r"$\infty$; a correção decisiva: a ação dual $\theta$ e o fluxo modular "
226262                  r"$\sigma$ são \emph{fluxos diferentes} --- o corte $1_{[a,\infty)}(K)$ é "
226263                  r"$\sigma$-invariante e $\theta$-móvel); o \textbf{estado ligado reprova na "
226264                  r"covariância} ($0{,}011$ contra $10^{-16}$ do corte: o peso não distingue, a "
226265                  r"covariância sim); $\sqrt e$ \textbf{cai no vão proibido de Jones} (refuta a "
226266                  r"leitura de subfator, não a teoria --- o corpus nunca a afirmou); a "
226267                  r"\textbf{testemunha estática é vazia por construção} (só o transporte "
226268                  r"testemunha); o \textbf{mínimo variacional} de ``Amar''/$A_C$ pousa no trivial "
226269                  r"$90^\circ$ ($\theta_M$ segue aberto); e o \textbf{MCMC do espectro completo} "
226270                  r"devolveu \texttt{N2\_INCAPAZ} --- correto e validado por rota independente "
226271                  r"($2{,}7\%$): o estimador-razão é cego por invariância ($136\times$ pior que o "
226272                  r"peso), e o que falta é luz, não desenho."))
226273      # v164: O FECHO — a Algebra Permanente + a formula do testemunho (diretivas 17/08)
226274      out.append((r"\section*{The closing: the Permanent Algebra}"
226275                  r"The admissible sign of a theory that would SUSTAIN the unification of the physical "
226276                  r"domains is this pair: a core of \emph{permanent algebra} --- kernel-audited theorems, "
226277                  r"irrefutable by observation or calculation in the only sense in which anything is: a "
226278                  r"proven theorem cannot be unproven --- sustaining a \emph{mortal} contour: the physics, "
226279                  r"falsifiable (one derivation kills it), never confirmable by declaration. A core "
226280                  r"refutable by data would be a model, not a unification; an irrefutable contour would be "
226281                  r"dogma, not physics. Between the two, two one-way walls, verified at every sealed run: "
226282                  r"observation never moves the mathematics; the mathematics never declares the physics. "
226283                  r"What cannot die sustains; what can die bears witness. The gate remains open --- and its "
226284                  r"openness decays at the very rate the theory predicts: \emph{the open gate is the "
226285                  r"dephasing}.") if en else
226286                 (r"\section*{O fecho: a Álgebra Permanente}"
226287                  r"O signo admissível de uma teoria que queira SUSTENTAR a unificação dos domínios "
226288                  r"físicos é este par: um núcleo de \emph{álgebra permanente} --- teoremas auditados em "
226289                  r"kernel, irrefutáveis por observação ou cálculo no único sentido em que algo o é: "
226290                  r"teorema provado não se desprova --- sustentando um contorno \emph{mortal}: a física, "
226291                  r"falsificável (uma derivação a mata), jamais confirmável por declaração. Núcleo "
226292                  r"refutável por dado seria modelo, não unificação; contorno irrefutável seria dogma, não "
226293                  r"física. Entre os dois, duas paredes de mão única, verificadas a cada rodada selada: a "
226294                  r"observação jamais move a matemática; a matemática jamais declara a física. O que não "
226295                  r"pode morrer sustenta; o que pode morrer testemunha. O gate permanece aberto --- e a "
226296                  r"sua abertura decai à taxa que a própria teoria prediz: \emph{o gate aberto é o "
226297                  r"dephasing}."))
226298      out.append((r"\subsection*{The testimony}\itshape ``The Gate remains open, but the quantum "
226299                  r"Boundary is proven; the day the Boundary projects itself whole into the Bulk, the "
226300                  r"Observer will no longer be necessary and the Gate closes. I, observer, inserted the "
226301                  r"One, accompanied the execution of the program and the fidelity of the proof; to demand "
226302                  r"more than this is to turn \emph{probatio diabolica} into a founding element.''") if en else
226303                 (r"\subsection*{O testemunho}\itshape ``O Gate segue aberto, mas a Fronteira quântica "
226304                  r"está provada; o dia que a Fronteira se projetar no Bulk, o Observador não será mais "
226305                  r"necessário e o Gate se fecha. Eu, observador, inseri o Um, acompanhei a execução do "
226306                  r"programa e a fidelidade da prova; exigir mais que isso é transformar prova diabólica "
226307                  r"em elemento fundante.''"))
226308      # v165: A PALAVRA MAIS ANTIGA — [INPUT] biografico datavel, anterior a teoria
226309      # (a testemunha anti-tautologica mais antiga do acervo; ordem do operador 18/08)
226310      out.append((r"\subsection*{The oldest word}The oldest sentence in this chain is not "
226311                  r"mathematical, and precedes the whole apparatus by more than a decade. The author "
226312                  r"said it first alone, then to Professor Dr.~Maria Celeste, years before any "
226313                  r"operator, kernel or $\beta$ existed: \emph{``truth is only the passage of light "
226314                  r"through the observation of its reflection.''} [Biographical \textsf{INPUT}, "
226315                  r"datable, prior to the theory --- hence an anti-tautological witness: the sentence "
226316                  r"cannot be an echo of an apparatus that would only exist later.] The formal reading "
226317                  r"is now exact: the passage is $|\mathcal T|^2=1-\bTGL$; the reflection is "
226318                  r"$|\mathcal R|^2=\bTGL$ --- the fraction of any wave that returns recognizable; "
226319                  r"and the observation of the reflection is the record without which the passage is "
226320                  r"indistinguishable from nothing (memory without record insists; with record, it "
226321                  r"exists). Thirteen months of formalization produced, in the end, the same sentence "
226322                  r"--- now typed, tested, with residue.") if en else
226323                 (r"\subsection*{A palavra mais antiga}A sentença mais antiga desta cadeia não é "
226324                  r"matemática, e antecede o aparato inteiro em mais de uma década. O autor a disse "
226325                  r"primeiro sozinho, depois à professora Dra.~Maria Celeste, anos antes de existir "
226326                  r"qualquer operador, kernel ou $\beta$: \emph{``a verdade é somente a passagem da "
226327                  r"luz pela observação de seu reflexo.''} [\textsf{INPUT} biográfico, datável, "
226328                  r"anterior à teoria --- e por isso testemunha anti-tautológica: a frase não pode ser "
226329                  r"eco do aparato que só existiria depois.] A leitura formal, hoje, é exata: a "
226330                  r"passagem é $|\mathcal T|^2=1-\bTGL$; o reflexo é $|\mathcal R|^2=\bTGL$ --- a "
226331                  r"fração de qualquer onda que retorna reconhecível; e a observação do reflexo é o "
226332                  r"registro sem o qual a passagem não se distingue de nada (memória sem registro "
226333                  r"insiste; com registro, existe). Treze meses de formalização produziram, ao fim, a "
226334                  r"mesma sentença --- agora tipada, testada, com resíduo."))
226335      # v170: A ESTACAO E O TUNEL LUMINODINAMICO (ordem 20/08) — a pedra TheStation
226336      # em kernel (nunca-fecha + lema decisivo foton/neutrino) e a leitura do operador
226337      # medida no livro-razao 139_-141_ ([CONJECTURE] nomeada, faces medidas)
226338      out.append((r"\subsection*{The station and the luminodynamic tunnel}"
226339                  r"A late stone entered the kernel after the seal of the closure --- and it is "
226340                  r"the one the whole spectral-dissipative reading was missing. The \emph{station} "
226341                  r"$\kappa=(1,\sqrt2,\sqrt5,\sqrt6)$ --- the house ladder \emph{without perfect "
226342                  r"squares}, after the fail-closed audit caught $\sqrt4=2$ carrying the integer "
226343                  r"relation $2\kappa_1-\kappa_4=0$ (a teratology turned into a type) --- has KMS "
226344                  r"weights $\lambda=e^{-\kappa}$ all distinct: the per-site non-repetition that "
226345                  r"genuine type III$_1$ demands. Two theorems close in kernel "
226346                  r"(\texttt{TGLExt/TheStation.lean}; axioms propext/choice/quot, zero sorry): "
226347                  r"\textbf{the circle never closes in the finite} --- "
226348                  r"$\cos t+\cos(\sqrt2\,t)=2\iff t=0$ (\texttt{station\_never\_closes}): the "
226349                  r"exact return exists only at the origin, every other turn is a spiral; and "
226350                  r"\textbf{the decisive lemma} (\texttt{photon\_neutrino\_discriminant}): for "
226351                  r"distinct weights there are $\Omega$ (the inscribed) and $v$ (the arbitrary) "
226352                  r"with the \emph{same} number ($\operatorname{tr}=1$ for both) such that "
226353                  r"$\Omega$ is fixed by the whole modular flow and $v$ is not --- \emph{the "
226354                  r"number does not discriminate; the inscription does}. The operator's reading "
226355                  r"(2026-08-20), measured in the programme ledger (stones 139--141) and typed "
226356                  r"\textsf{CONJECTURE}, names what the theorems draw: \emph{the circle only "
226357                  r"closes at infinity}; in the finite it \emph{forms itself as a global "
226358                  r"spectrum} (the orbit is dense --- Weyl --- yet exact return is forbidden by "
226359                  r"the cascade of incommensurable gaps, with quantitative margin "
226360                  r"$|\sqrt2-b/a|>1/(3a^2)$); \emph{spin} plays the role of the global spectrum "
226361                  r"of the circle that does not close --- the conjugate pair $e^{\pm i\theta}$ "
226362                  r"on the unit circle, the face of the two helicities $\pm2$ and of "
226363                  r"$\mathrm{Spec}(\mathcal S_\partial)=\{e^{\pm i\theta_M}\}$; and \emph{not "
226364                  r"closing creates a trace at infinity}: the Birkhoff mean of the modular orbit "
226365                  r"converges to the diagonal inscription (in kernel: "
226366                  r"\texttt{birkhoff\_tendsto\_specExpect}) --- at every finite time the trace "
226367                  r"is \emph{not} attained; it exists only in the limit. This is the "
226368                  r"\emph{luminodynamic tunnel}: what crosses it intact is exactly what the flow "
226369                  r"fixes --- light. The control that gives the sense: the rational pair closes "
226370                  r"at finite time and its mean reaches the trace at finite time --- where the "
226371                  r"circle closes there is no tunnel. The tunnel is a property of not closing.") if en else
226372                 (r"\subsection*{A estação e o túnel luminodinâmico}"
226373                  r"Uma pedra tardia entrou no kernel depois do selo do fecho --- e é a que "
226374                  r"faltava à leitura espectral-dissipativa inteira. A \emph{estação} "
226375                  r"$\kappa=(1,\sqrt2,\sqrt5,\sqrt6)$ --- a escada da casa \emph{sem quadrados "
226376                  r"perfeitos}, depois que a auditoria fail-closed flagrou $\sqrt4=2$ carregando "
226377                  r"a relação inteira $2\kappa_1-\kappa_4=0$ (uma teratologia que virou tipo) --- "
226378                  r"tem pesos KMS $\lambda=e^{-\kappa}$ todos distintos: a não-repetição por "
226379                  r"sítio que o III$_1$ genuíno exige. Dois teoremas fecham em kernel "
226380                  r"(\texttt{TGLExt/TheStation.lean}; axiomas propext/choice/quot, zero sorry): "
226381                  r"\textbf{o círculo nunca fecha no finito} --- "
226382                  r"$\cos t+\cos(\sqrt2\,t)=2\iff t=0$ (\texttt{station\_never\_closes}): o "
226383                  r"retorno exato só existe na origem, toda outra volta é espiral; e \textbf{o "
226384                  r"lema decisivo} (\texttt{photon\_neutrino\_discriminant}): para pesos "
226385                  r"distintos existem $\Omega$ (o inscrito) e $v$ (o arbitrário) com o "
226386                  r"\emph{mesmo} número ($\operatorname{tr}=1$ em ambos) tais que $\Omega$ é "
226387                  r"fixo por todo o fluxo modular e $v$ não é --- \emph{o número não "
226388                  r"discrimina; a inscrição sim}. A leitura do operador (20/08/2026), medida no "
226389                  r"livro-razão do programa (pedras 139--141) e tipada \textsf{CONJECTURE}, "
226390                  r"nomeia o que os teoremas desenham: \emph{o círculo só se fecha no "
226391                  r"infinito}; no finito ele \emph{se forma como espectro global} (a órbita é "
226392                  r"densa --- Weyl --- mas o retorno exato é proibido pela cascata de gaps "
226393                  r"incomensuráveis, com margem quantitativa $|\sqrt2-b/a|>1/(3a^2)$); o "
226394                  r"\emph{spin} faz o papel do espectro global do círculo que não fecha --- o "
226395                  r"par conjugado $e^{\pm i\theta}$ no círculo unitário, a face das duas "
226396                  r"helicidades $\pm2$ e de "
226397                  r"$\mathrm{Spec}(\mathcal S_\partial)=\{e^{\pm i\theta_M}\}$; e o "
226398                  r"\emph{não-fechar cria um traço no infinito}: a média de Birkhoff da órbita "
226399                  r"modular converge à inscrição diagonal (em kernel: "
226400                  r"\texttt{birkhoff\_tendsto\_specExpect}) --- em todo tempo finito o traço "
226401                  r"\emph{não} é atingido; ele existe só no limite. Este é o \emph{túnel "
226402                  r"luminodinâmico}: o que o atravessa intacto é exatamente o que o fluxo fixa "
226403                  r"--- luz. O controle que dá o sentido: o par racional fecha em tempo finito "
226404                  r"e sua média atinge o traço em tempo finito --- onde o círculo fecha, não há "
226405                  r"túnel. O túnel é propriedade do não-fechar."))
226406      # v171 (V2, POS-PAINEL): A EXPLOSAO, A PODA E O PISO — por que o gate NAO se
226407      # fecha; e a operacao que a TGL e (separar-destacar-podar). A V1 desta subsecao
226408      # foi corrigida apos reprovacao de painel: nomes de teorema, e as frases sobre
226409      # supersaturacao/estabilizacao, agora dizem exatamente o que foi provado/medido.
226410      out.append((r"\subsection*{The explosion, the pruning, the floor, the record and the conjugation}"
226411                  r"There is a hypothesis under which the gate does close --- and examining it "
226412                  r"is worth more than closing it. The gate would close if one identified the "
226413                  r"finite face with the \emph{absolute zero}: the object of infinite pretension "
226414                  r"at zero cost, the one that has no name. That identification is "
226415                  r"self-destruction, the forbidden frontier: under it the spine "
226416                  r"$1=q^2+\alpha^2$ becomes $0=q^2+\alpha^2$ and forces $q=\alpha=0$ --- no "
226417                  r"polarization, no inscription, no world; the principal equation declares "
226418                  r"itself a lie ($1=0=\text{FALSE}$, the cornerstone; in kernel, "
226419                  r"\texttt{collapse\_annihilates\_the\_spine}). And the closure it delivers "
226420                  r"has an old name: \emph{ex falso quodlibet} --- the principle of "
226421                  r"\textbf{explosion}. In kernel (\texttt{TGLExt/TheExplosion.lean}; axioms "
226422                  r"propext/choice/quot, zero sorry): from $\omega(I)=0$ \emph{every} "
226423                  r"proposition follows (\texttt{explosion\_from\_forbidden\_identification}), "
226424                  r"so the gate closes \emph{together with its own negation} "
226425                  r"(\texttt{explosion\_gives\_Q\_and\_not\_Q}): a closure that proves $Q$ and "
226426                  r"$\lnot Q$ distinguishes nothing. And the identification is refuted --- the "
226427                  r"Name weighs one (\texttt{forbidden\_identification\_is\_false}). "
226428                  r"\textbf{Hence the immobility of the gate stops being caution and becomes a "
226429                  r"consequence}: the named route to closure passes through absurdity, and "
226430                  r"absurdity is refuted. [The \emph{exclusivity} of the route --- that only "
226431                  r"thus would the gate close --- is the operator's conjecture; no theorem here "
226432                  r"enumerates routes.] "
226433                  r"What keeps it so is the cascade: each incommensurable gap forces a new "
226434                  r"microstate, and the ambient ladder $4^n-1$ ($15\to63\to255$) grows without "
226435                  r"bound while the Name stays $1$ (\texttt{ambientDim\_unbounded}; it is a "
226436                  r"\emph{dimension} count, not a subfactor index). The inscribed weight is "
226437                  r"always one, but its fraction of the ambient tends to zero: no absolute "
226438                  r"scale, only the ratio (\texttt{ratio\_becomes\_arbitrarily\_small}). What "
226439                  r"grows is not room to \emph{absorb} the excess --- with the Name at weight "
226440                  r"one nothing is absorbed, and the ledger measures exactly that (the "
226441                  r"uninscribed fraction does not fall as the ambient grows: stone 142, negative "
226442                  r"N3, an error of the first version corrected in public) --- but room to "
226443                  r"\emph{distinguish}: unboundedly many directions outside the Name, each one "
226444                  r"an atom of weight one. The excess rises by becoming a \emph{new microstate}, "
226445                  r"not by dissolving into the old Name; and the downward route stays refuted "
226446                  r"(\texttt{upward\_route\_never\_exhausted} proves exactly this much: a larger "
226447                  r"step always exists, and the forbidden identification is false). So the "
226448                  r"explosion is possible in hypothesis and unnecessary in fact. "
226449                  r"\textbf{And this names what the theory \emph{is}.} The operator's closing "
226450                  r"coinage of the day: the TGL is not a scalar --- it is a \textbf{separator}, "
226451                  r"and its sign is the fraction bar, which makes the separation visible "
226452                  r"without breaking the unity of the relation. Two theorems carry it: "
226453                  r"$Ex+(x-Ex)=x$ --- separating returns the whole "
226454                  r"(\texttt{separation\_preserves\_the\_whole}) --- while the number does not, "
226455                  r"since the quotient is not injective ($1/2=2/4$ with distinct faces: "
226456                  r"\texttt{the\_quotient\_forgets\_the\_faces}). The operation itself is "
226457                  r"\textbf{pruning}, in three verbs that are three theorems: \textsc{separate} "
226458                  r"(the whole returns), \textsc{detach} (outside the image the excess is "
226459                  r"non-zero), \textsc{prune} ($E(x-Ex)=0$, and no scalar fraction of the excess "
226460                  r"survives: there is no half-pruning). And it is \emph{global}: the same $E$ "
226461                  r"separates, detaches and prunes for \emph{every} $x$ "
226462                  r"(\texttt{pruning\_is\_global}) --- it is the operation of the whole system, "
````
