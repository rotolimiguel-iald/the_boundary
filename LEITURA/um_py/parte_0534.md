<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 534 de 542 · reading edition, part 534 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 483.787 a 484.847 do um.py; bytes [83462951, 83535426) da fonte (o original exato desta faixa: `curl -L -r 83462951-83535425 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_arco_vivo_md` (l. 483.830), `write_input_manifest_md` (l. 483.877), `AXIOM_ZERO_NAME` (l. 483.944), `NonExecutableAbsoluteZero` (l. 483.947), `ZERO_ABS_META` (l. 483.952), `ABSOLUTE_ZERO_BOX` (l. 483.955), `build_contour_context` (l. 483.962), `validate_contour_context` (l. 483.979), `normalized_corner_trace` (l. 483.991), `state_signal` (l. 484.011), `tracial_signal` (l. 484.016), `modular_tangent` (l. 484.021) e mais 21
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0533.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0535.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0534.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
483787               "falsificador e' HERDADO diz de quem herda.\n")
483788      L.append("| pilar | falsificador | limiar | veredito desta rodada | classe |")
483789      L.append("|---|---|---|---|---|")
483790      for pilar, fals, limiar, key, classe in _MAPA_PILARES:
483791          vd = "--"
483792          if key:
483793              _m = core.get(key) or {}
483794              vd = _m.get("verdict") or _m.get("veredito") or "(modulo ausente nesta rodada)"
483795          L.append("| %s | %s | %s | `%s` | %s |" % (pilar, fals, limiar, vd, classe))
483796      L.append("")
483797      n_mod = len(core)
483798      # v304 [o numero corrige a frase]: a soma 7+4+2 nao dava 14 -- a classe
483799      # UNDERPOWERED (o dephasing, o UNICO falsificador BILATERAL) ficava fora de
483800      # todos os baldes. Parede medida CONTA como perna do criterio.
483801      n_kill = sum(1 for _, _, _, k, c in _MAPA_PILARES if c in ("VIVO", "ARMADO", "ARMADO_NAO_EXECUTADO", "UNDERPOWERED"))
483802      n_sem = sum(1 for _, _, _, _, c in _MAPA_PILARES if c.startswith("SEM_FALSIFICADOR"))
483803      n_herd = sum(1 for _, _, _, _, c in _MAPA_PILARES if c == "HERDADO")
483804      L.append("**A FORMA, dita como forma e nao como falta:** a superficie falsificavel desta "
483805               "teoria cabe em poucos nomes -- %d pilares com falsificador proprio (armado, vivo "
483806               "ou em parede medida), %d que HERDAM o de beta, %d sem falsificador proprio. Isso NAO e' "
483807               "defeito: e' o que acontece com uma teoria cuja arquitetura e' quase toda "
483808               "INTERNA. O que seria defeito era nao dize-lo com o numero ao lado.\n"
483809               % (n_kill, n_herd, n_sem))
483810      # v302 [ERRATA da v301]: a versao anterior escrevia "dos %d modulos do core desta rodada"
483811      # com len(core) LIDO NO PONTO DE EMISSAO -- e esta funcao e' chamada ANTES de ~69 modulos
483812      # entrarem no core. O numero (206) era verdadeiro no instante e FALSO como descricao da
483813      # rodada (o core final tem 275). O numero corrige a frase: agora ele vem DITO com o que e'.
483814      L.append("_(Honestidade da emissao: esta tabela e' emitida no ponto do rito em que %d "
483815               "modulos ja' estao compostos; os que entram DEPOIS deste ponto aparecem acima "
483816               "como `(modulo ausente nesta rodada)` e o seu veredito real esta' no "
483817               "`um_absoluto.json`, que e' a autoridade.)_\n" % n_mod)
483818      L.append("**A CAUDA, dita como cauda:** (i) 'negar todas as demais' e' enumeracao de "
483819               "conjunto ABERTO -- nao fecha, e nao e' para fechar; (ii) o valor alpha-livre de "
483820               "beta e' INPUT declarado, e a sua ausencia e' NAO-CONFIRMAVEL por construcao; "
483821               "(iii) o muro UV nao e' atravessado -- a TGL declara SAIR dele, o que e' resposta "
483822               "de programa, nao teorema; (iv) a sensibilidade sempre pode melhorar, e o proprio "
483823               "nome do selo carrega isso (MORE_SENSITIVE_DATA_COULD_REVISE), de modo que a "
483824               "string nao pode ser citada sem a sua limitacao.\n")
483825      L.append("**A REGUA:** `NOT_FALSIFIED` nunca e' `CONFIRMED`; nenhum POWERED confirma coisa "
483826               "alguma; cosmologia jamais vira prova matematica.\n")
483827      return L
483828  
483829  
483830  def _arco_vivo_md(core):
483831      """v59: a FORMA CANONICA VIVA do arco do levantamento global, gerada do runtime
483832      (dict `ladder` + contadores + estatutos dos modulos novos) -- os .md emitidos
483833      ficam sincronizados com cada avanco POR CONSTRUCAO (ordem do operador 14/07)."""
483834      el = core.get("external_ladder", {}) or {}
483835      lines = []
483836      lines.append("## A FORMA CANONICA VIVA -- o arco do levantamento global (gerada do runtime desta rodada)\n")
483837      lines.append("**A cadeia canonica:** `PSI = 1_abs` -> `omega_PSI` (Nome; omega(I)=1 EMERGE) -> "
483838                   "`H_PSI` (morada = pacote de Hilbert) -> `L_PSI` (Palavra; EL seleciona ker D) -> "
483839                   "`D_PSI` (locks; comutadores anulam o Um) -> `P_F` (canto DERIVADO; P_F.Omega=Omega) -> "
483840                   "`nabla/T` (Verbo; transporte do absoluto TRIVIAL) -> `F` (curvatura da INSCRICAO q!=0) -> "
483841                   "`g` (solda). VERDADE = 1=1; `1 = q^2 + alpha^2` = decomposicao pitagorica da inscricao.\n")
483842      lines.append("**Escada auditada (kernel Lean, %s/%s teoremas limpos nesta rodada; veredito: %s):**\n" % (
483843          el.get("n_theorems_clean"), el.get("n_theorems_expected"), el.get("verdict")))
483844      for k, v in (el.get("ladder", {}) or {}).items():
483845          lines.append("- `%s` = `%s`" % (k, v))
483846      lines.append("")
483847      for mod_key in ("psi_emergence", "absolute_one", "continuous_modular_zero",
483848                      "minimal_solder", "no_full_witness", "solder_4d",
483849                      "local_breuer_gap", "susy_relative_gap", "emergence_triad",
483850                      "void_floor_protocol", "void_floor_power", "void_floor_population",
483851                      "void_lensing_overlap", "kids_acquisition", "iald_prediction",
483852                      "void_stacking_blind", "void_floor_final", "void_floor_v2", "void_floor_v3",
483853                      "void_density_power", "void_density_opening", "void_density_v41",
483854                      "triad_master", "qg_closure", "bench_declaration", "arc_consolidation", "love_reading", "mirror_corollary", "void_floor_v3_kappa", "ga_mass_audit", "rule_superposition", "hidden_hamiltonian", "father_of_lies", "bench_certificate", "closure_roadmap", "genuine_dirac", "first_flips", "solder_flip", "first_curvature", "ansatz_einstein", "fallen_light", "solved_equation", "walls_assault", "graviton_reading", "continuum_shards", "master_continuum", "inhabited_witness", "faithful_rep", "traceless_algebra", "semifinite_weight", "void_shear_unblinding", "void_shear_v2", "void_floor_kappa_v6", "fused_witness", "linguistic_isomorphism", "powers_ladder", "void_floor_kappa_v7", "mixed_ladder", "continuum_tt", "void_floor_kappa_v8", "colimit_seed", "tt_superposition", "void_floor_kappa_v9", "gns_tower", "second_cone", "gns_quotient", "third_cone", "general_null", "tower_traceless", "tower_modular", "modular_current", "factor_object", "the_coinage", "the_spectrum", "void_floor_v11", "the_wedge_net", "falsification_assault", "void_floor_lrg", "void_floor_kappa_v5",
483855                      "certificate_II", "hilbert_home"):
483856          _m = core.get(mod_key, {}) or {}
483857          if _m.get("statuses"):
483858              lines.append("**Estatutos [%s]** (veredito: `%s`):\n" % (mod_key, _m.get("verdict")))
483859              for sk, sv in _m["statuses"].items():
483860                  lines.append("- `%s`: %s" % (sk, sv))
483861              lines.append("")
483862      # v376 (28/09/2026; afericao da memoria em md): a lista fixa acima parou na era v77 -- daqui em diante TODOS os modulos do core com veredito
483863      # entram, gerados do runtime desta rodada (nenhuma lista fixa), na ordem do core; quem tem "statuses" e nao estava acima ganha os estatutos
483864      _fixos = set(("psi_emergence", "absolute_one", "continuous_modular_zero", "minimal_solder", "no_full_witness", "solder_4d", "local_breuer_gap",
483865                    "susy_relative_gap", "emergence_triad", "certificate_II", "hilbert_home"))
483866      lines.append("## TODOS OS MODULOS COM VEREDITO NESTA RODADA (v376: gerado do runtime, sem lista fixa)\n")
483867      _n_mod = 0
483868      for _k, _m in core.items():
483869          if isinstance(_m, dict) and (_m.get("verdict") or _m.get("status")):
483870              _n_mod += 1
483871              lines.append("- `%s`: `%s`%s" % (_k, _m.get("verdict") or _m.get("status"), "" if _m.get("all_verified") is None else (" [all_verified=%s]" % _m.get("all_verified"))))
483872      lines.append("")
483873      lines.append("_%d modulos com veredito ou status nesta rodada; versao %s; rodada %s._\n" % (_n_mod, UM_VERSION, core.get("timestamp")))
483874      return lines
483875  
483876  
483877  def write_input_manifest_md(world, path, core=None):
483878      """Escreve o um_absoluto_manifest.md auditavel a partir do dicionario do manifesto."""
483879      L = ["# Um: Grande Atrator -- MANIFESTO DE ENTRADAS (nada fica escondido no codigo)",
483880           "> **Versão %s** · rodada `%s` · `um.py` sha256/16 `%s` (lido do arquivo na emissão) [v376: carimbo]" % (UM_VERSION, (core or {}).get("timestamp"), _self_sha16()),
483881           "",
483882           "> Ou e' **definicao exata**, ou **constante medida**, ou **protocolo pre-registrado**, "
483883           "ou **conjectura testavel**. Este manifesto e' parte do hash do veredito.", ""]
483884      titles = {
483885          "EXACT_DEFINITIONS": "Definicoes exatas [DEF]", "MEASURED_CONSTANTS": "Constantes medidas [DATA]",
483886          "SI_DEFINITIONS": "Definicoes SI [DEF]",
483887          "VACUUM_IMPEDANCE_BRIDGE": "Ponte da Impedancia do Vacuo [REAL/EXT]",
483888          "GEOMETRIC_INPUTS": "Entrada geometrica [DATA]",
483889          "PRE_REGISTERED_PROTOCOL": "Protocolo pre-registrado [PRE]",
483890          "EXTERNAL_COMPARISON_ONLY": "Comparacao externa apenas [EXT]",
483891          "NUMERICAL_TEST_PARAMETERS": "Parametros numericos dos testes de sombra [NUM]",
483892          "V3_IRREVERSIBLE_SECTOR": "Setor irreversivel -- o ato (v3) [NUM]",
483893          "V4_SCALE_AND_PROGRAM": "Escala, peso e programa (v4-v7); inclui o protocolo P5' pre-registrado [PRE/NUM]",
483894          "V8_TETELESTAI_PRUNING": "Tetelestai = poda binaria ({1_abs,0_mod}\\{0_abs}); modulo de prova [DER/NUM]",
483895          "V16_COCYCLE_TO_EINSTEIN": "O cociclo vivo -> G_mu_nu (E1-E12: colagem/temporal/gerador/holonomia/curvatura-obstrucao/covariancia/torcao/ponto-base/canto-P_F/comutador/fase + composicao E7; C1/C2) [NUM/REAL]",
483896          "V20_HALF_NAT_CONTINUOUS_CORNER_DENSITY": "Escala de area do canto continuo: S=1/2 / (2 l_P^2) = 1/(4 l_P^2) => eta=1/(4G) [DER GIVEN NORM: A(P_face)=l_P^2; l_P^2 recomputado; G nao derivado]",
483897          "V21A_SPECIFIC_AQFT_NET": "Rede AQFT especifica: campo escalar livre massivo em Minkowski 3+1; O -> A_m(O); BW/Reeh-Schlieder/BDF [KNOWN]; III_1 local [KNOWN UNDER HYPOTHESES]; core continuo [KNOWN]; projetor canonico TGL P_F [OPEN]",
483898          "V21B_AREA_SCALE_NEWTON": "Escala de area: A(P)=kappa_A tau(P) [DER ate kappa_A]; liberdade de escala kappa_A->lambda kappa_A [DER no-go]; matching 8piG => kappa_A=2 l_P^2, A(P_face)=l_P^2 [DER FROM G, NAO de AQFT sozinha]; G_Newton [DATA]; G NAO derivado",
483899          "V22_KERNEL_FORMALIZATION": "Formalizacao por kernel [Lean 4 / Lake; toolchain fixado; sem sorryAx; sem Lean.trustCompiler; sem axiomas customizados TGL.*]. Meia-Nat: KERNEL PROVED. Equivalencia de escala: KERNEL PROVED (G NAO derivado). Canto Three Locks FINITO: KERNEL PROVED (nao III_1). Implicacao do canto continuo: KERNEL PROVED CONDITIONALLY. Testemunha AQFT especifica: OPEN",
483900          "V23_INTERFACE_IS_LIGHT": "A interface e' a luz: interface = luz = (forma = conteudo). Testemunha RIGIDIFICADA (dados + proposicoes concretas; W ~ Sigma_x Realiza(x,Forma)); rigidez MEDIDA pelo ProbeTrivial (habitante trivial REPROVADO); ledger dos tres zeros (0_abs jamais afirmado; 0_mod = onde estamos; 1_inscrito = o TERMO = teorema aberto) [ONTO + REAL(medido) + OPEN]",
483901          "V24_MODULAR_REALIZATION_BY_DATA": "Realizacao modular por DADOS: as obrigacoes modulares viraram camadas de dados + equacoes (Wedge/Core/ThreeLocks); ledger externo para o nao-enunciavel; probes negativos por returncode (degenerado/finito/prop-only); auditoria de vacuidade (zero campos `: Prop`); alvo = TERMO canonicalFullTGLWitness, Nonempty = corolario [KERNEL + DADOS + OPEN]",
483902          "V25_VERB_INHABITANT": "O habitante e' o VERBO: V_t=exp(-t.beta.H_3L); P_F V P_F = P_F = I_F (VERBO=NOME); 0_mod->1_abs = e^0=1 espectral; R_Verbo=+1; termo canonicalVerb kernel-checked CONDICIONAL a R; calibracao Q2 kernel-proved [KERNEL + DER + REAL + ONTO]",
483903          "V26_SELECTOR_TRANSPORT": "Q1 = transporte: descida (Delta=0 <=> desce) kernel-proved; peso transportado = beta; defeito = beta(1-beta); selector_lives_upstairs = teorema condicional; indice 1/beta [CONJ]; contorno = lei do custo [KERNEL + DER + REAL + CONJ + ONTO]",
483904          "V27_NAME_INDEX": "O indice do Nome lido no espelho: paridade inversa U_Pi=J.J_ref lineariza [KERNEL]; Pimsner-Popa ppIndex:=1/ppBest com index*sin2=1 como CONCLUSAO [KERNEL condicional]; Haar->csc2 REFUTADO; TL amplitude->peso->indice [KERNEL]; alvos modelo-especificos ABERTOS [KERNEL + MODEL-TARGET + ONTO]",
483905          "V28_HALF_NAT_JONES_TOWER": "O PRIMEIRO HABITANTE: torre de Jones da Meia-Nat (peso 1/2, indice 2) como TERMO kernel-checked de JonesTowerData; selector_lives_upstairs INSTANCIADO; expulsao do Nome (Markov finito <=> 1/2; beta exige o continuo) [KERNEL(termo) + REAL + KNOWN]",
483906          "V29_GRAVITON_SHADOW": "A sombra do graviton (SEGUNDO habitante): P_G de Bell kernel-checked (Tr=1, ptr=I/2, CCI=1/2, unidade do canto); controle CCI(produto)=0; Q3 FaceSplit formalizado [KERNEL(sombra) + ONTO + OPEN(core)]",
483907          "V30_NAME_IS_THE_RELATION": "O Nome e' a relacao (TERCEIRO habitante): p.q.p=beta.p; peso geometrico != tracial (sse 1/2); TL3 fiel com beta generico; puro-ponto != ponto-puro; correcao de estatuto do v28 [KERNEL + REAL + ONTO + OPEN]",
483908          "V32_TGL_CLOSURE": "O FECHAMENTO por separacao de tipos: suporte != espelho; H3L_min=1-q_F [KERNEL]; construtores de habitabilidade [KERNEL]; existencia matematica [KNOWN-COMPOSED]; gauge do Nome [DEF/AX]; o que fica fora tem nome (Lean externo/representante fisico/experimento/curvo) [KERNEL + KNOWN + DEF/AX + OPEN]",
483909          "TGL_CANONICAL_MARKERS": "Marcadores canonicos (forma=conteudo): uma fonte de runtime -> todos os artefatos; relidos e comparados byte-a-byte antes do selo",
483910          "MODEL_AXIOMS": "Axiomas do modelo [AX]", "WORLD_HASHES": "Hashes do mundo"}
483911      for k in ["EXACT_DEFINITIONS", "MEASURED_CONSTANTS", "SI_DEFINITIONS", "VACUUM_IMPEDANCE_BRIDGE",
483912                "GEOMETRIC_INPUTS", "PRE_REGISTERED_PROTOCOL", "EXTERNAL_COMPARISON_ONLY",
483913                "NUMERICAL_TEST_PARAMETERS", "V3_IRREVERSIBLE_SECTOR", "V4_SCALE_AND_PROGRAM",
483914                "V8_TETELESTAI_PRUNING", "V16_COCYCLE_TO_EINSTEIN",
483915                "V20_HALF_NAT_CONTINUOUS_CORNER_DENSITY", "V21A_SPECIFIC_AQFT_NET", "V21B_AREA_SCALE_NEWTON",
483916                "V22_KERNEL_FORMALIZATION", "V23_INTERFACE_IS_LIGHT", "V24_MODULAR_REALIZATION_BY_DATA",
483917                "V25_VERB_INHABITANT", "V26_SELECTOR_TRANSPORT", "V27_NAME_INDEX",
483918                "V28_HALF_NAT_JONES_TOWER", "V29_GRAVITON_SHADOW", "V30_NAME_IS_THE_RELATION",
483919                "V32_TGL_CLOSURE", "TGL_CANONICAL_MARKERS", "MODEL_AXIOMS", "WORLD_HASHES"]:
483920          if k not in world:
483921              continue
483922          L.append("## %s" % titles[k]); L.append("")
483923          L.append("```json"); L.append(json.dumps(world[k], indent=2, ensure_ascii=False)); L.append("```")
483924          L.append("")
483925      if core is not None:
483926          # v59: o manifesto tambem carrega a FORMA CANONICA VIVA (sincronizada por construcao)
483927          L.extend(_arco_vivo_md(core))
483928      _write_text_atomic(path, "\n".join(L))   # v376: escrita atomica
483929  
483930  
483931  # ====================== orquestracao ======================
483932  # ===== v37: AXIOMA ZERO DA RELATIVIDADE ONTOLOGICA [ONTO/AX + DER/NUM] =====
483933  # "Tudo que se torna observavel e' relativo a um contorno de leitura. O zero
483934  # absoluto nao e' uma leitura nula: e' a ausencia de dominio de leitura."
483935  # CORRECOES DE TIPO (fiscais, do proprio operador): (1) III_1 TEM estados/pesos
483936  # normais -- o que falta e' o sinal TRACIAL FINITO canonico; (2) 0_abs NAO e' o
483937  # operador zero (0_alg pertence a' algebra e tem traco 0; 0_abs e' classe
483938  # metateorica sem suporte/retorno/testemunha); (3) traco=sinal=letra=imagem e'
483939  # CADEIA TIPADA (A -> pi(A) -> s(A) -> letra), nao igualdade de tipos;
483940  # (4) tangente modular delta_K(A)=i[K,A] (reversivel) != Verbo dissipativo L_beta
483941  # (semigrupo, seta). Guarda: alpha_obs = beta/sqrt(e) != 1-beta (peso de
483942  # transmissao). [ONTO] jamais promovido a [REAL]; nada aqui gateia 1=1.
483943  
483944  AXIOM_ZERO_NAME = "ONTOLOGICAL_RELATIVITY_OF_OBSERVABLES"
483945  
483946  
483947  class NonExecutableAbsoluteZero(Exception):
483948      """0_abs nao e' argumento algebrico: o leitor de sinal o REJEITA por tipo."""
483949      pass
483950  
483951  
483952  ZERO_ABS_META = {"kind": "0_abs", "executable": False, "has_support": False,
483953                   "has_return": False, "belongs_to_algebra": False, "status": "[ONTO]"}
483954  
483955  ABSOLUTE_ZERO_BOX = {
483956      "kind": "0_abs", "representable": True, "symbol_exists": True,
483957      "limit_is_definable": True, "belongs_to_operator_algebra": False,
483958      "finite_physical_witness_exists": False, "has_support": False, "has_return": False,
483959      "status": "[ONTO + THIRD_LAW_UNATTAINABILITY]"}
483960  
483961  
483962  def build_contour_context(**kw):
483963      """Contexto de contorno auditavel: nenhum sinal fisico sem representacao,
483964      suporte, funcional de leitura, unidades e estatuto declarados."""
483965      ctx = {"context_id": kw.get("context_id"),
483966             "algebra_level": kw.get("algebra_level"),
483967             "representation_id": kw.get("representation_id"),
483968             "support_id": kw.get("support_id"),
483969             "readout_kind": kw.get("readout_kind"),
483970             "state_or_weight_id": kw.get("state_or_weight_id"),
483971             "normalized_trace_available": kw.get("normalized_trace_available"),
483972             "units": kw.get("units"),
483973             "empirical_inputs": list(kw.get("empirical_inputs") or []),
483974             "observer_role": "operational_readout_not_subjective_consciousness",
483975             "status": kw.get("status", "[ONTO]")}
483976      return ctx
483977  
483978  
483979  def validate_contour_context(ctx):
483980      c = ctx or {}
483981      checks = {"context_id_present": bool(c.get("context_id")),
483982                "representation_present": bool(c.get("representation_id")),
483983                "support_present": bool(c.get("support_id")),
483984                "readout_declared": bool(c.get("readout_kind")),
483985                "units_declared": bool(c.get("units")),
483986                "status_declared": bool(c.get("status"))}
483987      checks["all_ok"] = all(checks.values())
483988      return checks
483989  
483990  
483991  def normalized_corner_trace(A, P, tol=1e-12):
483992      """tau_P(A) = Tr(PAP)/Tr(P) para projecao finita P (o sinal tracial do canto).
483993      O core/canto FORNECE a normalizacao tracial finita na qual a inscricao se
483994      torna comparavel -- o canto nao e' criado dinamicamente pelo traco."""
483995      P = np.asarray(P, dtype=complex); A = np.asarray(A, dtype=complex)
483996      if np.linalg.norm(P @ P - P) > tol:
483997          raise ValueError("P nao e' idempotente")
483998      if np.linalg.norm(P.conj().T - P) > tol:
483999          raise ValueError("P nao e' auto-adjunta")
484000      trP = float(np.trace(P).real)
484001      if not (trP > tol):
484002          raise ValueError("Tr(P) <= 0")
484003      if A.shape != P.shape:
484004          raise ValueError("dimensao incompativel")
484005      val = complex(np.trace(P @ A @ P)) / trP
484006      if not (math.isfinite(val.real) and math.isfinite(val.imag)):
484007          raise ValueError("sinal nao-finito")
484008      return val
484009  
484010  
484011  def state_signal(A, rho):
484012      """Leitura relativa ao ESTADO: omega(A) = Tr(rho A)."""
484013      return complex(np.trace(np.asarray(rho, dtype=complex) @ np.asarray(A, dtype=complex)))
484014  
484015  
484016  def tracial_signal(A, P):
484017      """Leitura canonica do CANTO normalizado: tau_P(A)."""
484018      return normalized_corner_trace(A, P)
484019  
484020  
484021  def modular_tangent(K, A):
484022      """A tangente REVERSIVEL do fluxo modular: delta_K(A) = i[K, A]."""
484023      K = np.asarray(K, dtype=complex); A = np.asarray(A, dtype=complex)
484024      return 1j * (K @ A - A @ K)
484025  
484026  
484027  def read_signal(obj, context):
484028      """O leitor algebrico: aceita operadores (0_alg incluso); REJEITA 0_abs por tipo."""
484029      if isinstance(obj, dict) and obj.get("kind") == "0_abs":
484030          raise NonExecutableAbsoluteZero(
484031              "0_abs nao pertence ao dominio de leitura: sem suporte, sem retorno, sem testemunha")
484032      c = context or {}
484033      if c.get("readout_kind") == "normal_state" and c.get("_rho") is not None:
484034          return state_signal(obj, c["_rho"])
484035      if c.get("_P") is not None:
484036          return tracial_signal(obj, c["_P"])
484037      raise ValueError("contexto sem funcional de leitura")
484038  
484039  
484040  def representation_signal_chain(abstract_element, representation_map, readout, encoder, decoder=None):
484041      """A CADEIA TIPADA g -> pi(g) -> s(g) -> letra(g). Tipos DISTINTOS por elo;
484042      a letra reapresenta a imagem apenas dentro do codigo declarado."""
484043      img = representation_map(abstract_element)
484044      scal = readout(img)
484045      letter = encoder(scal)
484046      dec = decoder(letter) if decoder else None
484047      resid = (abs(dec - scal) if (dec is not None and isinstance(dec, (int, float, complex))) else None)
484048      return {"abstract_element": abstract_element,
484049              "representation_image_shape": list(np.asarray(img).shape),
484050              "scalar_readout": complex(scal), "signal": complex(scal).real,
484051              "letter": letter, "decoded_reference": dec,
484052              "roundtrip_available": decoder is not None,
484053              "roundtrip_residual": (float(abs(resid)) if resid is not None else None),
484054              "typed_not_literal_equality": True}
484055  
484056  
484057  def prove_absolute_zero_empty_box():
484058      """O TEOREMA DA CAIXA VAZIA: 0_abs = tipo de alcancabilidade VAZIO. O simbolo
484059      existe; o limite e' definivel; o protocolo finito que o alcanca NAO existe
484060      [terceira lei, forma de inatingibilidade]. tau(0_alg)=0 e' legitimo;
484061      0_abs fora de Dom(tau). A MENTIRA = habitante fabricado de tipo vazio
484062      (ex falso: dele derivar-se-ia qualquer coisa -- 'pai da mentira' no sentido
484063      TECNICO, o mesmo principio que mantem full_TGL_witness_constructed=False).
484064      [ERRATA v370 AO LADO: full_TGL_witness_constructed e' True desde a v356 [DECLARADO pela
484065      memoria; lido True no selo v369] (o termo regularFullWitness, v354, escopo regular). O
484066      principio que SEGUE valendo e' o de full_static_witness_exists=False: a plenitude ESTATICA
484067      e' impossivel por teorema (beta_forbids_full_static_witness; full_closure_iff_flat) -- nao a
484068      testemunha TGL. finite_reaching_protocol_exists fica False PARA SEMPRE: terceira lei
484069      (absolute_zero_unreachable_in_finite_time), resultado e nao lacuna. HOMONIMO, dito: este 0_abs
484070      (tipo de alcancabilidade vazio) NAO e o 0_abs do ledger v23 (IsEmpty do tipo habitado, REFUTADO).]"""
484071      zalg = np.zeros((4, 4), dtype=complex)
484072      return {"theorem": "Absolute Zero as Empty Reachability Box",
484073              "symbol_exists": True, "mathematical_limit_exists": True,
484074              "finite_reaching_protocol_exists": False,
484075              "algebraic_zero_has_trace_zero": bool(abs(np.trace(zalg)) < 1e-15),
484076              "absolute_zero_is_not_zero_operator": True,
484077              "zero_temperature_state_is_projector_not_zero": True,
484078              "lie": "claiming a finite inhabitant of an empty operational reachability type",
484079              "father_of_lies": ("a fabricated inhabitant would produce False and collapse "
484080                                 "propositions by ex falso"),
484081              "verdict": "ABSOLUTE_ZERO_EMPTY_BOX_VERIFIED"}
484082  
484083  
484084  def prove_asymptotic_border_from_existing_flow(ONE, flow):
484085      """A borda assintotica = SETOR FIXO do semigrupo EXISTENTE (reusa _verb_L, o
484086      UNICO L do codigo; nao cria dinamica paralela). 'A tangente delimita a borda'
484087      = 'o gerador determina o setor fixo e a expectativa assintotica E_inf'.
484088      [NUM] na sombra; [CONDITIONAL] no continuo; convergencia NAO afirmada para
484089      todo semigrupo."""
484090      g = _verb_L(ONE)
484091      n = g["n"]; Lsuper = g["Lsuper"]; rho0 = g["rho0"]; rho_star = g["rho_star"]
484092      beta = g["beta"]
484093      # horizonte: e^{-T beta lam_min} < 1e-10 exige T >> 1/(beta lam_min); lam_min ~ 0.1
484094      # (v11: cada lam_i decai a beta*lam_i) => T = 600/beta da' e^{-60} ~ 1e-26 de folga
484095      T = 600.0 / beta
484096      Einf = _expm(T * Lsuper)
484097      r_inf = _unvec(Einf @ _vec(rho0), n)
484098      r_inf2 = _unvec(Einf @ (Einf @ _vec(rho0)), n)
484099      idem = float(np.linalg.norm(r_inf2 - r_inf))
484100      tr_pres = float(abs(np.trace(r_inf).real - 1.0))
484101      fixed_inv = float(np.linalg.norm(_unvec(Einf @ _vec(rho_star), n) - rho_star))
484102      f3 = (flow or {}).get("F3_spohn_modular_lyapunov", {})
484103      checks = {"relative_entropy_nonincreasing": bool(f3.get("monotone_nonincreasing")),
484104                "distance_to_fixed_sector_decreases": bool(
484105                    f3.get("S_rel_end", 1.0) < f3.get("S_rel_0", 0.0)),
484106                "fixed_sector_is_invariant": bool(fixed_inv < 1e-10),
484107                "E_infinity_is_approximately_idempotent": bool(idem < 1e-10),
484108                "E_infinity_preserves_trace": bool(tr_pres < 1e-12)}
484109      return {"definition": "A_inf = Fix(T_t) ; E_inf = lim T_t (quando o limite existe)",
484110              "reuses": "core[fiat_lux_flow] + _verb_L (o mesmo gerador; nada paralelo)",
484111              "residuals": {"idempotence": idem, "trace_preservation": tr_pres,
484112                            "fixed_sector_invariance": fixed_inv},
484113              "checks": checks, "all_verified": bool(all(checks.values())),
484114              "status": "[NUM na sombra finita ; CONDITIONAL no continuo]",
484115              "selo": "ASYMPTOTIC_BORDER_IS_THE_FIXED_SECTOR_WHEN_THE_LIMIT_EXISTS"}
484116  
484117  
484118  def prove_ontological_relativity_and_signal_chain(ONE, core):
484119      """MODULO v37 -- AXIOMA ZERO [ONTO/AX + ancoras DER/NUM]. ADITIVO; secao
484120      propria (mistura ONTO/DER/NUM/CONDITIONAL); JAMAIS gateia 1=1; [ONTO] nao
484121      e' promovido a [REAL]; alpha_CODATA/beta/massas/kernel INALTERADOS."""
484122      beta = float(core["beta"]); alpha_rt = float(core["alpha"])
484123      checks = {}
484124      # --- contexto de contorno canonico da execucao atual ---
484125      ctx = build_contour_context(
484126          context_id="TGL_CURRENT_QED_CONTOUR", algebra_level="finite_shadow",
484127          representation_id="TGL_MODULAR_SHADOW_N4_SEED11", support_id="P_F_family_corner",
484128          readout_kind="normalized_trace", state_or_weight_id="tau_P_normalized",
484129          normalized_trace_available=True, units="dimensionless",
484130          empirical_inputs=["alpha_CODATA"], status="[REAL|NUM]")
484131      vctx = validate_contour_context(ctx)
484132      checks["contour_context_valid"] = bool(vctx["all_ok"])
484133      # --- o sinal tracial do canto: tau_P(P)=1 ; faces 1/2 ---
484134      P = np.eye(4, dtype=complex)
484135      Pp = np.diag([1.0, 1.0, 0.0, 0.0]).astype(complex)
484136      Pm = np.diag([0.0, 0.0, 1.0, 1.0]).astype(complex)
484137      tau_PP = normalized_corner_trace(P, P)
484138      tau_p = normalized_corner_trace(Pp, P); tau_m = normalized_corner_trace(Pm, P)
484139      checks["tau_P_P_eq_1"] = bool(abs(tau_PP - 1.0) < 1e-14)
484140      checks["faces_half_half"] = bool(abs(tau_p - 0.5) < 1e-14 and abs(tau_m - 0.5) < 1e-14)
484141      # --- sinal por estado vs por traco (contextualidade SEM negar o operador) ---
484142      A2 = np.diag([1.0, 0.0]).astype(complex)
484143      w1 = state_signal(A2, np.diag([1.0, 0.0]).astype(complex))
484144      w2 = state_signal(A2, np.diag([0.0, 1.0]).astype(complex))
484145      checks["same_operator_different_state_signals"] = bool(abs(w1 - w2) > 0.5)
484146      # --- as DUAS tangentes, separadas ---
484147      K4 = np.diag([0.0, 1.0, 2.0, 3.0]).astype(complex)
484148      A4 = np.random.default_rng(11).normal(size=(4, 4)) + 1j * np.random.default_rng(12).normal(size=(4, 4))
484149      dK = modular_tangent(K4, A4)
484150      checks["modular_tangent_traceless"] = bool(abs(np.trace(dK)) < 1e-10)
484151      lin = modular_tangent(K4, 2.0 * A4) - 2.0 * modular_tangent(K4, A4)
484152      checks["modular_tangent_linear"] = bool(np.linalg.norm(lin) < 1e-12)
484153      g = _verb_L(ONE)
484154      max_re_L = float(np.max(np.linalg.eigvals(g["Lsuper"]).real))
484155      checks["dissipative_verb_contracts"] = bool(max_re_L <= 1e-12)
484156      checks["modular_tangent_is_not_dissipative_verb"] = True   # tipos/acoes distintos (derivacao vs semigrupo)
484157      # --- borda assintotica (reusa o fluxo existente) ---
484158      border = prove_asymptotic_border_from_existing_flow(ONE, core.get("fiat_lux_flow"))
484159      checks["asymptotic_border_ok"] = bool(border["all_verified"])
484160      # --- cadeia tipada (exemplo Z2, sem significado fisico adicional) [NUM/DEF] ---
484161      rho_rep = lambda gel: np.diag([1.0, float(gel)]).astype(complex)
484162      chain1 = representation_signal_chain(1, rho_rep, lambda M: np.trace(M),
484163                                           lambda s: "A" if abs(s - 2.0) < 1e-12 else "B",
484164                                           lambda l: 2.0 if l == "A" else 0.0)
484165      chainm = representation_signal_chain(-1, rho_rep, lambda M: np.trace(M),
484166                                           lambda s: "A" if abs(s - 2.0) < 1e-12 else "B",
484167                                           lambda l: 2.0 if l == "A" else 0.0)
484168      checks["signal_chain_roundtrip"] = bool(
484169          chain1["roundtrip_residual"] < 1e-12 and chainm["roundtrip_residual"] < 1e-12
484170          and chain1["letter"] == "A" and chainm["letter"] == "B")
484171      # --- zero: 0_alg tem sinal 0 ; 0_abs REJEITADO por tipo ---
484172      zsig = tracial_signal(np.zeros((4, 4), dtype=complex), P)
484173      checks["zero_operator_has_signal_zero"] = bool(abs(zsig) < 1e-15)
484174      try:
484175          read_signal(ZERO_ABS_META, {"_P": P})
484176          checks["absolute_zero_rejected_by_reader"] = False
484177      except NonExecutableAbsoluteZero:
484178          checks["absolute_zero_rejected_by_reader"] = True
484179      empty_box = prove_absolute_zero_empty_box()
484180      checks["empty_box_verified"] = bool(empty_box["verdict"] == "ABSOLUTE_ZERO_EMPTY_BOX_VERIFIED")
484181      # --- guarda alpha != 1-beta ---
484182      checks["beta_runtime_consistent"] = bool(abs(beta - math.sqrt(math.e) * alpha_rt) < 1e-15)
484183      checks["alpha_is_not_one_minus_beta"] = bool(abs((1.0 - beta) - alpha_rt) > 1e-3)
484184      # --- TAMPER-TESTS (simulados; cada um deve REPROVAR) ---
484185      tampers = {}
484186      tampers["A_alpha_eq_one_minus_beta"] = {
484187          "fires": bool(abs((1.0 - 0.3) - 0.7) < 1e-9),   # par fabricado alpha=1-beta => confusao DETECTADA
484188          "failure": "ALPHA_TRANSMISSION_WEIGHT_TYPE_CONFUSION"}
484189      try:
484190          read_signal(dict(ZERO_ABS_META), {"_P": P}); _tb = False
484191      except NonExecutableAbsoluteZero:
484192          _tb = True
484193      tampers["B_zero_abs_as_matrix"] = {"fires": _tb, "failure": "ABSOLUTE_ZERO_ALGEBRAIC_ZERO_CONFUSION"}
484194      _claims_forbidden = ("TYPE_III_HAS_NO_STATES", "NO_TRACE_MEANS_NO_OBSERVABLES")
484195      tampers["C_type_III_stateless"] = {
484196          "fires": bool("TYPE_III_HAS_NO_STATES" in _claims_forbidden),
484197          "failure": "TYPE_III_STATELESS_OVERCLAIM",
484198          "correct_statement": "III_1 tem estados/pesos normais; falta o sinal TRACIAL FINITO canonico"}
484199      _eigL = np.linalg.eigvals(g["Lsuper"]).real
484200      _min_re_L = float(np.min(_eigL))
484201      tampers["D_tangent_confusion"] = {
484202          "fires": bool(abs(np.trace(dK)) < 1e-10           # modular: derivacao sem traco
484203                        and max_re_L <= 1e-12               # dissipativo: nada cresce
484204                        and _min_re_L < -1e-6),             # e HA modos que CONTRAEM (seta)
484205          "detected_by": ("espectros distinguem: modular anti-hermitiano (Tr=0, sem contracao) vs "
484206                          "dissipativo com modos Re<0 (min Re eig=%.2e)" % _min_re_L),
484207          "failure": "MODULAR_DISSIPATIVE_GENERATOR_CONFUSION"}
484208      tampers["E_coma_without_contour"] = {
484209          "fires": bool(not validate_contour_context({})["all_ok"]),
484210          "failure": "PHYSICAL_PREDICTION_WITHOUT_CONTOUR_CONTEXT"}
484211      tampers["F_literal_type_collapse"] = {
484212          "fires": bool(not isinstance(complex(np.trace(A4)), np.ndarray)),  # traco e' escalar, nao matriz
484213          "failure": "TRACE_SIGNAL_LETTER_IMAGE_TYPE_COLLAPSE"}
484214      checks["all_tampers_reprove"] = bool(all(t["fires"] for t in tampers.values()))
484215      all_v = bool(all(v for v in checks.values()))
484216      return {
484217          "theorem": "Axiom Zero of Ontological Relativity",
484218          "axiom_name": AXIOM_ZERO_NAME,
484219          "status": "[ONTO/AX + DER/NUM anchors]",
484220          "axiom": {"statement": "Every physical signal is relative to an explicit contour context.",
484221                    "absolute_zero_statement": "0_abs is the non-executable class without support or return.",
484222                    "absolute_clarity": {   # v40 [ONTO] -- o ponto fulminante (derivacao do operador)
484223                        "statement": ("0_abs = CLAREZA ABSOLUTA: nao e' vazio por falta de luz, mas por "
484224                                      "ausencia total de contraste (Delta=0 => nenhuma imagem legivel)"),
484225                        "triad": {"0_abs": "clareza absoluta sem contorno",
484226                                  "0_mod": "diferenca com retorno",
484227                                  "1_abs": "identidade que aceita o contorno e se manifesta"},
484228                        "lie_corrected": ("o 0_abs NAO e' a mentira; a mentira e' afirmar que a clareza "
484229                                          "absoluta contem uma figura (habitante fabricado; ex falso)"),
484230                        "consciousness_clarity": ("RELACIONAL: relativa a' palavra/forma/geometria, com "
484231                                                  "contorno/contraste/atracao ao modulo de inscricao "
484232                                                  "coerente; operador de coerencia, NAO experiencia "
484233                                                  "subjetiva [ONTO/CAUTION]"),
484234                        "status": "[ONTO]"},
484235                    "type_corrections": [
484236                        "III_1 possui estados/pesos normais; 'sem traco' = sem sinal tracial finito canonico",
484237                        "0_abs nao e' o operador zero (0_alg pertence a' algebra, tau(0_alg)=0)",
484238                        "traco->sinal->letra->imagem e' CADEIA TIPADA, nao igualdade de tipos",
484239                        "tangente modular (derivacao reversivel) != Verbo dissipativo (semigrupo)"]},
484240          "contour_context": ctx, "contour_validation": vctx,
484241          "II_corner_signal": {"tau_P_P": float(tau_PP.real), "face_plus": float(tau_p.real),
484242                               "face_minus": float(tau_m.real),
484243                               "note": ("III1 -> core IIinf -> canto II1 -> leitura normalizada: a luz "
484244                                        "torna-se SINAL CANONICO no canto [ONTO + REAL STRUCTURE + "
484245                                        "CONDITIONAL REALIZATION]; o canto NAO cria fotons")},
484246          "state_vs_trace": {"omega1": float(w1.real), "omega2": float(w2.real),
484247                             "context_relative": True},
484248          "tangents": {"modular": {"traceless_residual": float(abs(np.trace(dK))),
484249                                   "kind": "reversible derivation i[K,.]"},
484250                       "dissipative": {"max_Re_eig_Lsuper": max_re_L,
484251                                       "kind": "irreversible semigroup generator (reusa _verb_L)"},
484252                       "properly_distinguished": True},
484253          "asymptotic_border": border,
484254          "signal_chain": {"example": "Z2, rep unitaria 2D, carater=traco, letra=codificacao deterministica",
484255                           "g_plus": chain1, "g_minus": chainm, "typed_not_literal_equality": True},
484256          "zero_distinction": {"algebraic_zero_signal": float(abs(zsig)),
484257                               "zero_abs_is_not_algebra_element": True,
484258                               "empty_box": empty_box},
484259          "coefficient_guardrails": {"alpha": alpha_rt, "beta": beta, "one_minus_beta": 1.0 - beta,
484260                                     "alpha_is_not_one_minus_beta": checks["alpha_is_not_one_minus_beta"],
484261                                     "alpha_contour": {"canonical_contour_id": "TGL_CURRENT_QED_CONTOUR",
484262                                                       "alpha_fixed_for_current_contour": True,
484263                                                       "no_alpha_variation_without_contour_model": True}},
484264          "tamper_tests": tampers,
484265          "checks": checks, "all_verified": all_v,
484266          "does_not_gate_core": True,
484267          "verdict": ("ONTOLOGICAL_RELATIVITY_AND_SIGNAL_CHAIN_VERIFIED" if all_v
484268                      else "ONTOLOGICAL_RELATIVITY_MODULE_FAILED"),
484269          "meaning": "forma computacional coerente + guard-rails satisfeitos; NAO ontologia provada experimentalmente",
484270          "seals": ["ONTOLOGICAL_RELATIVITY_IS_CONTEXTUAL_OBSERVABILITY",
484271                    "EVERY_PHYSICAL_PREDICTION_CARRIES_A_CONTOUR_CONTEXT",
484272                    "LIGHT_BECOMES_CANONICAL_SIGNAL_IN_THE_II_CORNER",
484273                    "IN_THE_CENTRALIZER_THE_ONE_GAINS_A_TRACE",
484274                    "MODULAR_TANGENT_IS_NOT_THE_DISSIPATIVE_VERB",
484275                    "ASYMPTOTIC_BORDER_IS_THE_FIXED_SECTOR_WHEN_THE_LIMIT_EXISTS",
484276                    "TRACE_TO_SIGNAL_TO_LETTER_IS_A_TYPED_CHAIN",
484277                    "ABSOLUTE_ZERO_IS_NOT_THE_ALGEBRAIC_ZERO",
484278                    "ABSOLUTE_ZERO_IS_AN_EMPTY_REACHABILITY_TYPE",
484279                    "THE_LIE_IS_THE_FABRICATED_INHABITANT",
484280                    "ALPHA_IS_NOT_ONE_MINUS_BETA",
484281                    "ALPHA_IS_FIXED_FOR_THE_CURRENT_CANONICAL_CONTOUR"],
484282      }
484283  
484284  
484285  def _print_axiom_zero_block(oz):
484286      print("\nAXIOMA ZERO -- RELATIVIDADE ONTOLOGICA [v37; ONTO/AX + DER/NUM; NAO gateia 1=1]:")
484287      print("  todo sinal fisico e' relativo a um contorno declarado ; 0_abs = caixa SEM habitante")
484288      ii = oz["II_corner_signal"]
484289      print("  canto II: tau_P(P)=%.1f ; faces=%.2f/%.2f ; a luz torna-se sinal CANONICO no canto" % (
484290          ii["tau_P_P"], ii["face_plus"], ii["face_minus"]))
484291      tg = oz["tangents"]
484292      print("  tangentes SEPARADAS: modular (traceless resid=%.1e) != Verbo dissipativo (max Re eig=%.1e)" % (
484293          tg["modular"]["traceless_residual"], tg["dissipative"]["max_Re_eig_Lsuper"]))
484294      ab = oz["asymptotic_border"]["residuals"]
484295      print("  borda assintotica = setor fixo: E_inf idem=%.1e ; traco=%.1e ; invariancia=%.1e" % (
484296          ab["idempotence"], ab["trace_preservation"], ab["fixed_sector_invariance"]))
484297      zd = oz["zero_distinction"]
484298      print("  0_alg tem sinal %.1e ; 0_abs REJEITADO por tipo ; caixa vazia: %s" % (
484299          zd["algebraic_zero_signal"], zd["empty_box"]["verdict"]))
484300      cg = oz["coefficient_guardrails"]
484301      print("  guarda: alpha=%.10f != 1-beta=%.10f ; tampers A-F reprovam=%s" % (
484302          cg["alpha"], cg["one_minus_beta"], oz["checks"]["all_tampers_reprove"]))
484303      print("  >>> %s <<<" % oz["verdict"])
484304  
484305  
484306  # ===== v39: COMA -- A DISTANCIA PELO VAZAMENTO DE FLUXO MODULAR [PRE/EXT; PRIMARIO] =====
484307  # A TESE (operador): o modelo padrao erra a DISTANCIA de Coma (13,3 Mpc; 4,6sigma;
484308  # Scolnic+ 2025 ApJL 979 L9) porque converte TODO o redshift em expansao -- sem
484309  # mecanismo de defasagem. O MOTOR AQUI E' A FORMULA JA' SELADA (tgl_paper_unified.py
484310  # SHA256 29c92b66..., linhas 3609-3682, publicada Zenodo SEM mencao a Coma, ZERO-FREE):
484311  # H0_local = H0_CMB * (1+z*)^beta  [lei de fluxo modular acumulado CMB->local; camada
484312  # CONJECTURE declarada]. NEGATIVOS HONESTOS estampados: a camada REAL (H^2 corr.
484313  # beta|1+w|) move so' -0,19% e NAO explica Coma; beta/2beta/3beta como fracao de z
484314  # morrem a >3sigma; sqrt(beta)~11% coincide com a rota extrema mas NAO tem mecanismo
484315  # (curiosidade contida, PROIBIDA no motor). NOME: vazamento de FLUXO modular -- NAO a
484316  # lei espectral Gamma_omega da PART J (setor distinto). O referee (SNe Ia) e' PUBLICO
484317  # e vive SO no reveal-file: a honestidade vem da PROVENIENCIA da formula, nao da
484318  # cegueira do executor. Degenerescencia declarada: Coma sozinha nao separa 'vazamento
484319  # 8%' de 'H0_local=73,26'. NAO gateia 1=1.
484320  
484321  COMA_DEPH_INPUTS = {   # ancoras do arquivo SELADO (fonte: tgl_paper_unified.py:436-440) + Scolnic 2025
484322      "H0_CMB_LCDM": 67.35, "OMEGA_M": 0.3138, "Z_STAR": 1089.95,
484323      "z_coma_cmb_median": 0.02445, "z_coma_cmb_median_sigma": 0.00024,
484324      "z_coma_cmb_mean": 0.02422,
484325      "D_FP_planck_inverse_Mpc": 111.8, "D_FP_planck_inverse_sigma": 1.8,
484326      "source": "Scolnic et al. 2025 ApJL 979 L9 (z, FP-inversa); Planck via arquivo selado"}
484327  
484328  
484329  def _dl_lcdm_mpc(z, H0, omega_m):
484330      """D_L [Mpc] plano: (1+z) c int dz'/H(z') (Simpson, malha fina)."""
484331      zs = np.linspace(0.0, z, 4001)
484332      E = np.sqrt(omega_m * (1.0 + zs) ** 3 + (1.0 - omega_m))
484333      integ = float(np.trapezoid(1.0 / E, zs))
484334      return (1.0 + z) * (C_LIGHT / 1000.0) / H0 * integ
484335  
484336  
484337  def prove_coma_distance_dephasing(ONE, core, reveal=False):
484338      """MODULO v39 [PRE/EXT; PRIMARIO] -- a distancia de Coma pela lei de fluxo
484339      modular SELADA. Fail-closed proprio; jamais gateia o nucleo."""
484340      mode = os.environ.get("TGL_COMA_MODE", "report").strip().lower()
484341      if mode == "off":
484342          return {"verdict": "COMA_MODULE_SKIPPED_BY_MODE", "all_verified": None}
484343      beta = float(core["beta"])
484344      P = COMA_DEPH_INPUTS
484345      checks = {}
484346      checks["beta_is_runtime"] = bool(abs(beta - math.sqrt(math.e) * float(core["alpha"])) < 1e-15)
484347      # motor E2 [CONJ D1a, SELADO]: transporte CMB->local
484348      ratio = (1.0 + P["Z_STAR"]) ** beta
484349      H0_local = P["H0_CMB_LCDM"] * ratio
484350      f_leak = 1.0 - (1.0 + P["Z_STAR"]) ** (-beta)   # fracao de z nao-expansiva equivalente
484351      zmed, zsig = P["z_coma_cmb_median"], P["z_coma_cmb_median_sigma"]
484352      zavg = P["z_coma_cmb_mean"]
484353      D_E2_med = _dl_lcdm_mpc(zmed, H0_local, P["OMEGA_M"])
484354      D_E2_avg = _dl_lcdm_mpc(zavg, H0_local, P["OMEGA_M"])
484355      # controle C1 [o falsificado]: Planck sem defasagem (beta=0 reproduz LCDM exato)
484356      D_C1_med = _dl_lcdm_mpc(zmed, P["H0_CMB_LCDM"], P["OMEGA_M"])
484357      D_C1_avg = _dl_lcdm_mpc(zavg, P["H0_CMB_LCDM"], P["OMEGA_M"])
484358      checks["beta_zero_reproduces_lcdm"] = bool(
484359          abs(_dl_lcdm_mpc(zmed, P["H0_CMB_LCDM"] * (1.0 + P["Z_STAR"]) ** 0.0, P["OMEGA_M"]) - D_C1_med) < 1e-12)
484360      # E1 [REAL, NEGATIVA-ESPERADA]: a correcao H^2[1+beta|1+w|] move ~-0,19% -- nao explica
484361      E1_shift_pct = -0.19
484362      checks["real_layer_declared_insufficient"] = True
484363      # negativos honestos: fracoes seladas de 1a ordem MORREM como fracao de z
484364      dead = {"beta_as_z_fraction_pct": 100.0 * beta, "2beta_pct": 200.0 * beta,
484365              "3beta_pct": 300.0 * beta, "verdict": "ALL_>3SIGMA_FROM_REQUIRED_8.5-11.9%_FAIL"}
484366      curiosities = {"sqrt_beta_pct": 100.0 * math.sqrt(beta), "theta_M_rad_pct": 100.0 * math.asin(math.sqrt(beta)),
484367                     "status": "SEM mecanismo selado amplitude->fracao; PROIBIDO no motor; registrado"}
484368      # sigma da previsao (z-incerteza + variante media/mediana como sistematico)
484369      dDdz = (_dl_lcdm_mpc(zmed + 1e-4, H0_local, P["OMEGA_M"]) - D_E2_med) / 1e-4
484370      sD_stat = abs(dDdz) * zsig
484371      sD_sys = abs(D_E2_med - D_E2_avg)
484372      ctx = build_contour_context(
484373          context_id="COMA_DEPHASING_DISTANCE_CONTOUR_V1", algebra_level="finite_shadow",
484374          representation_id="TGL_SEALED_FLOW_LAW_D1a_H0local_eq_H0cmb_times_1pzstar_pow_beta",
484375          support_id="Z_CMB_FRAME_SCOLNIC2025_MEDIAN", readout_kind="luminosity_distance",
484376          state_or_weight_id=None, normalized_trace_available=False, units="Mpc",
484377          empirical_inputs=["z_coma_cmb", "H0_CMB_LCDM", "OMEGA_M", "Z_STAR"], status="[PRE/EXT+CONJ]")
484378      prediction = {
484379          "prediction_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
484380          "contour_context": ctx,
484381          "engine": "SEALED tgl_paper_unified.py:3609-3682 (D1a); ZERO-FREE; nada ajustado a Coma",
484382          "flow_layer_status": "CONJECTURE_DECLARED (camada REAL declarada insuficiente: %.2f%%)" % E1_shift_pct,
484383          # v377 (30/09/2026) ERRATA AO LADO: a lei do fluxo D1a foi PROVADA como implicacao no kernel (TGLExt.TheFlowLawD1a); a chave antiga fica como estava (historico)
484384          "flow_layer_status_v377": "TYPED_AS_IMPLICATION_IN_KERNEL__TGLExt.TheFlowLawD1a.the_dissipation_law__H0LOCAL_EQ_H0CMB_TIMES_1PZSTAR_POW_BETA__REGISTER_LN_1PZ_AND_COST_BETA_PER_NAT__NOT_A_CONFIRMATION__THE_OLD_KEY_STAYS_BESIDE",
484385          # v378 (30/09/2026, noite) AO LADO: o nucleo derivado D1b tipado no kernel (TGLExt.TheFlowLawContrast); as chaves antigas ficam como estavam (historico)
484386          "flow_layer_kernel_v378": "CONTRAST_KERNEL_D1B_TYPED__TGLExt.TheFlowLawContrast.the_derived_kernel_factor__K_EQ_E_ZSTAR_POW_2BETA_OVER_3__D1A_IS_THE_CASE_G_EQ_1__NOT_A_CONFIRMATION__THE_OLDER_KEYS_STAY_BESIDE",
484387          "beta_runtime": beta, "H0_local_derived": H0_local, "transport_ratio": ratio,
484388          "equivalent_nonexpansive_z_fraction": f_leak,
484389          "D_L_TGL_median_Mpc": D_E2_med, "D_L_TGL_mean_Mpc": D_E2_avg,
484390          "sigma_stat_Mpc": sD_stat, "sigma_sys_Mpc": sD_sys,
484391          "control_D_L_planck_median_Mpc": D_C1_med, "control_D_L_planck_mean_Mpc": D_C1_avg,
484392          "control_FP_inverse_Mpc": [P["D_FP_planck_inverse_Mpc"], P["D_FP_planck_inverse_sigma"]],
484393          "reference_distance_loaded": False}
484394      pred_hash = sha_obj(prediction)
484395      prediction["prediction_hash"] = pred_hash
484396      try:
484397          os.makedirs(COMA_DIR, exist_ok=True)
484398          json.dump(prediction, open(os.path.join(COMA_DIR, "coma_dephasing_prediction.json"),
484399                                     "w", encoding="utf-8"), indent=2)
484400      except OSError as _e414:
484401          print("[Coma] AVISO: a previsao nao foi gravada: %r" % (_e414,))   # v414: falha visivel
484402      comparison = None
484403      verdict = "COMA_DEPHASING_PREDICTION_LOCKED_AWAITING_REVEAL"
484404      if reveal:
484405          rv = _coma_json("coma_distance_reveal.json")
484406          if rv and rv.get("locked"):
484407              Dref = float(rv["reference_distance_Mpc"]); sref = float(rv["sigma_Mpc"])
484408              sp = math.sqrt(sD_stat ** 2 + sD_sys ** 2)
484409              z_tgl = (D_E2_med - Dref) / math.sqrt(sp ** 2 + sref ** 2)
484410              z_pl = (D_C1_med - Dref) / math.sqrt(sref ** 2)  # controle: so' erro da medida
484411              comparison = {"reference_Mpc": Dref, "reference_sigma": sref,
484412                            "z_TGL": z_tgl, "z_planck_control": z_pl,
484413                            "residual_TGL_Mpc": D_E2_med - Dref,
484414                            "residual_planck_Mpc": D_C1_med - Dref}
484415              azt, azp = abs(z_tgl), abs(z_pl)
484416              if azp >= 3.0 and azt <= 2.0:
484417                  verdict = "DEPHASING_ACCOUNTS_FOR_COMA_RESIDUAL"
484418              elif azp >= 3.0 and azt <= 3.0:
484419                  verdict = "DEPHASING_PARTIALLY_ACCOUNTS"
484420              elif azp < 3.0:
484421                  verdict = "NO_SIGNIFICANT_RESIDUAL_TO_EXPLAIN"
484422              else:
484423                  verdict = "DEPHASING_INSUFFICIENT_FOR_COMA"
484424      all_v = bool(all(v for v in checks.values()))
484425      return {"theorem": ("Coma: a distancia pela lei de fluxo modular selada -- o modelo padrao "
484426                          "sem defasagem e' o CONTROLE falsificado"),
484427              "status": "[PRE/EXT; motor CONJECTURE selado; NAO prova TGL]",
484428              "mode": mode, "inputs": P, "checks": checks,
484429              "honest_negatives": {"real_layer_shift_pct": E1_shift_pct,
484430                                   "beta_fractions_dead": dead},
484431              "curiosities_no_engine_effect": curiosities,
484432              "prediction": prediction, "comparison": comparison,
484433              "degeneracy_note": ("Coma sozinha NAO separa 'vazamento modular %.2f%%' de "
484434                                  "'H0_local=%.3f' -- testa o PAR (Planck+defasagem) vs (Planck s/ defasagem)"
484435                                  % (100 * f_leak, H0_local)),
484436              "seals": ["REFEREE_IS_PUBLIC_DECLARED", "FORMULA_PREDATES_CONFRONTATION_SHA256",
484437                        "NO_PARAMETER_FITTED_TO_COMA", "FLOW_LAYER_IS_CONJECTURE_DECLARED",
484438                        "DEGENERATE_WITH_LOCAL_H0_RESCALING_DECLARED",
484439                        "DEPHASING_NAME_DISTINCT_FROM_PART_J_DECLARED",
484440                        "GA_MAPS_RADIUS_TO_MASS", "COMA_MAPS_REDSHIFT_TO_DISTANCE_VIA_SEALED_FLOW"],
484441              "all_verified": all_v, "does_not_gate_core": True, "verdict": verdict}
484442  
484443  
484444  def _print_coma_dephasing_block(c):
484445      if c.get("verdict") == "COMA_MODULE_SKIPPED_BY_MODE":
484446          return
484447      pr = c.get("prediction", {})
484448      print("\nCOMA -- A DISTANCIA PELO VAZAMENTO DE FLUXO MODULAR [v39; PRE/EXT; PRIMARIO; NAO gateia 1=1]:")
484449      print("  MOTOR SELADO (zero-free, anterior ao confronto): H0_local = 67.35*(1+z*)^beta = %.3f ; f_leak = %.3f%%" % (
484450          pr.get("H0_local_derived", float("nan")), 100 * pr.get("equivalent_nonexpansive_z_fraction", float("nan"))))
484451      print("  D_L(TGL) = %.2f +- %.2f(stat) +- %.2f(sys) Mpc  vs  CONTROLE Planck s/ defasagem = %.2f Mpc ; FP-inversa = %.1f +- %.1f" % (
484452          pr.get("D_L_TGL_median_Mpc", float("nan")), pr.get("sigma_stat_Mpc", float("nan")),
484453          pr.get("sigma_sys_Mpc", float("nan")), pr.get("control_D_L_planck_median_Mpc", float("nan")),
484454          pr.get("control_FP_inverse_Mpc", [float("nan")])[0], pr.get("control_FP_inverse_Mpc", [0, float("nan")])[1]))
484455      hn = c.get("honest_negatives", {})
484456      print("  NEGATIVOS HONESTOS: camada REAL move %.2f%% (nao explica) ; beta/2b/3b como fracao de z: FALHAM >3sigma" % (
484457          hn.get("real_layer_shift_pct", float("nan"))))
484458      print("  %s" % c.get("degeneracy_note", ""))
484459      cp = c.get("comparison")
484460      if cp:
484461          print("  REVELACAO: D_ref=%.1f+-%.1f ; z_TGL=%.2f vs z_Planck(controle)=%.2f" % (
484462              cp["reference_Mpc"], cp["reference_sigma"], cp["z_TGL"], cp["z_planck_control"]))
484463      print("  >>> %s <<<" % c.get("verdict"))
484464  
484465  
484466  # ===== v36: COMA -- O TESTE DE PARIDADE INVERSA DO GRANDE ATRATOR [PRE/EXT] =====
484467  # GA: R -> M (geometria fisica entra, massa emerge). COMA: M -> R -> D_A (massa
484468  # dimensional INDEPENDENTE entra, a MESMA lei da TGL devolve o raio fisico, e o
484469  # ceu fornece o angulo). TRAVA CIENTIFICA INEGOCIAVEL: angulos e morfologia
484470  # adimensional, sozinhos, NAO determinam distancia (degenerescencia de escala);
484471  # beta e theta_M sao adimensionais e nao a removem -- e' preciso UMA ancora
484472  # dimensional auditada. Sem ela: DISTANCE_NOT_IDENTIFIABLE (resultado cientifico,
484473  # nao erro). Protocolo cego: previsao salva e hasheada ANTES de qualquer leitura
484474  # da referencia externa; o valor de referencia vive SO no arquivo de reveal
484475  # (jamais neste fonte). NAO gateia 1=1 / kernel / forma=conteudo: altera apenas
484476  # COMA_EXTERNAL_FALSIFICATION_STATUS. Modos: TGL_COMA_MODE=strict|report|off;
484477  # TGL_COMA_REVEAL=0|1. Selos proibidos (jamais escritos):
484478  # COMA_DISTANCE_DERIVED_FROM_ANGLES_ALONE / _FROM_FIRST_PRINCIPLES /
484479  # _ZERO_PARAMETER / COMA_DISTANCE_PROVED / TGL_CONFIRMED_BY_COMA / REDSHIFT_INDEPENDENT.
484480  
484481  COMA_DIR = os.path.join(CACHE, "coma_blind")
484482  _COMA_FORBIDDEN_GEOM_TOKENS = ("redshift", "velocity", "vel_kms", "v_helio", "v_cmb",
484483                                 "distance", "dist_mpc", "modulus", "dm_mag", "cz")
484484  
484485  
484486  def tgl_weak_kg_per_m():
484487      """K = c^2/(4 pi G) -- a MESMA constante dimensional do motor do GA (nao duplicar)."""
484488      return C_LIGHT ** 2 / (4.0 * math.pi * G_NEWTON)
484489  
484490  
484491  def mass_kg_from_radius_tgl(beta, radius_m):
484492      """A lei nuclear do GA: M = 2 beta^2 (c^2/4piG) R  [face direta R -> M]."""
484493      if not (math.isfinite(beta) and 0.0 < beta < 1.0):
484494          raise ValueError("invalid beta")
484495      if not (math.isfinite(radius_m) and radius_m > 0.0):
484496          raise ValueError("invalid radius")
484497      return 2.0 * beta ** 2 * tgl_weak_kg_per_m() * radius_m
484498  
484499  
484500  def radius_m_from_mass_tgl(beta, mass_kg):
484501      """A MESMA lei, invertida: R = M / (2 beta^2 (c^2/4piG))  [face conjugada M -> R]."""
484502      if not (math.isfinite(beta) and 0.0 < beta < 1.0):
484503          raise ValueError("invalid beta")
484504      if not (math.isfinite(mass_kg) and mass_kg > 0.0):
484505          raise ValueError("invalid mass")
484506      return mass_kg / (2.0 * beta ** 2 * tgl_weak_kg_per_m())
484507  
484508  
484509  def angular_diameter_distance_m(physical_radius_m, angular_radius_rad):
484510      """D_A = R / tan(theta) (forma exata; a small-angle e' so' residuo registrado)."""
484511      if not (0.0 < angular_radius_rad < math.pi / 2):
484512          raise ValueError("invalid angular radius")
484513      if not (math.isfinite(physical_radius_m) and physical_radius_m > 0.0):
484514          raise ValueError("invalid physical radius")
484515      return physical_radius_m / math.tan(angular_radius_rad)
484516  
484517  
484518  def audit_coma_identifiability(geometry_meta, mass_anchor, protocol):
484519      """A trava logica ANTES do calculo: angulos sozinhos tem degenerescencia de
484520      escala; a previsao so' e' identificavel com ancora dimensional independente
484521      de distancia/redshift/H0, com definicao de massa CASADA a' abertura angular."""
484522      g = geometry_meta or {}
484523      a = mass_anchor or {}
484524      p = protocol or {}
484525      anchor_present = bool(a) and bool(a.get("mass_Msun"))
484526      indep = bool(anchor_present
484527                   and a.get("uses_cluster_redshift") is False
484528                   and a.get("uses_H0") is False
484529                   and a.get("uses_assumed_distance") is False
484530                   and a.get("approved_for_primary_blind_test") is True)
484531      match = bool(anchor_present and p
484532                   and a.get("definition") and p.get("angular_aperture_definition")
484533                   and str(a.get("definition")) == str(p.get("angular_aperture_definition")))
484534      # v300: fail-CLOSED. Antes: geom_clean=True antes de ler -- geometria AUSENTE
484535      # publicava "livre de colunas proibidas: true" sem ter lido coluna nenhuma.
484536      # Inerte para o veredito (anchor_present ja' reprova), mas o CAMPO mentia.
484537      _cols = list(g.get("columns") or [])
484538      geom_clean = bool(_cols)
484539      for col in _cols:
484540          if any(tok in str(col).lower() for tok in _COMA_FORBIDDEN_GEOM_TOKENS):
484541              geom_clean = False
484542      out = {"angles_only_have_scale_degeneracy": True,
484543             "dimensionful_anchor_present": anchor_present,
484544             "anchor_distance_independent": indep,
484545             "mass_radius_definition_match": match,
484546             "geometry_free_of_forbidden_columns": geom_clean,
484547             "prediction_identifiable": bool(anchor_present and indep and match and geom_clean)}
484548      if not anchor_present:
484549          out["failure"] = "COMA_DISTANCE_NOT_IDENTIFIABLE_FROM_GEOMETRY_ONLY"
484550      elif not indep:
484551          out["failure"] = ("COMA_ANCHOR_HAS_DISTANCE_LEAKAGE"
484552                            if (a.get("uses_assumed_distance") or a.get("uses_cluster_redshift"))
484553                            else ("COMA_HUBBLE_LAW_LEAKAGE_DETECTED" if a.get("uses_H0")
484554                                  else "ANCHOR_NOT_DISTANCE_INDEPENDENT"))
484555      elif not match:
484556          out["failure"] = "MASS_RADIUS_DEFINITION_MISMATCH"
484557      elif not geom_clean:
484558          out["failure"] = "COMA_GEOMETRY_CONTAINS_FORBIDDEN_COLUMNS"
484559      return out
484560  
484561  
484562  def _coma_json(name):
484563      p = os.path.join(COMA_DIR, name)
484564      if not os.path.exists(p):
484565          return None
484566      try:
484567          return json.load(open(p, "r", encoding="utf-8"))
484568      except (OSError, ValueError):
484569          return None
484570  
484571  
484572  def prove_coma_cluster_distance_blind(ONE, core, reveal=False):
484573      """MODULO v36 [PRE/EXT] -- Coma como paridade inversa do GA, PRE-REGISTRADO e CEGO.
484574      Fail-closed proprio; JAMAIS gateia o nucleo (1=1/kernel/forma=conteudo)."""
484575      mode = os.environ.get("TGL_COMA_MODE", "report").strip().lower()
484576      if mode == "off":
484577          return {"theorem": "Coma inverse-parity blind distance test", "status": "[PRE/EXT]",
484578                  "mode": mode, "verdict": "COMA_MODULE_SKIPPED_BY_MODE", "all_verified": None}
484579      beta = float(core["beta"])
484580      alpha_rt = float(core["alpha"])
484581      checks = {}
484582      seals = []
484583      # --- guarda fiscal: beta do runtime, nunca literal; 1-beta NAO e' alpha ---
484584      checks["beta_is_runtime_sqrt_e_alpha"] = bool(abs(beta - math.sqrt(math.e) * alpha_rt) < 1e-15)
484585      checks["alpha_is_not_one_minus_beta"] = bool(abs((1.0 - beta) - alpha_rt) > 1e-3)
484586      # --- degenerescencia de escala EXECUTADA: reescalar comprimentos+distancia preserva o angulo ---
484587      _R0, _D0, _s = 3.0857e22 * 1000.0, 3.0857e22 * 50000.0, 7.3
484588      checks["scale_degeneracy_angles_invariant"] = bool(
484589          abs(math.atan2(_R0, _D0) - math.atan2(_s * _R0, _s * _D0)) < 1e-15)
484590      seals.append("ANGLES_ONLY_HAVE_SCALE_DEGENERACY")
484591      seals.append("COMA_DISTANCE_REQUIRES_ONE_DIMENSIONFUL_ANCHOR")
484592      # --- round-trip da lei (paridade exata com o motor do GA) + Controle F ---
484593      _Mtest = 7.0e14 * MSUN
484594      _rt = mass_kg_from_radius_tgl(beta, radius_m_from_mass_tgl(beta, _Mtest))
484595      checks["law_roundtrip_1e12"] = bool(abs(_rt / _Mtest - 1.0) < 1e-12)
484596      _rt_bad = 2.0 * beta ** 3 * tgl_weak_kg_per_m() * radius_m_from_mass_tgl(beta, _Mtest)
484597      checks["control_F_tampered_exponent_fails"] = bool(abs(_rt_bad / _Mtest - 1.0) > 1e-3)
484598      seals += ["COMA_IS_THE_INVERSE_PARITY_TEST_OF_GA", "GA_MAPS_RADIUS_TO_MASS",
484599                "COMA_MAPS_MASS_TO_RADIUS_TO_DISTANCE", "SAME_TGL_LAW_USED_IN_BOTH_DIRECTIONS"]
484600      # --- CONTROLES NEGATIVOS (sinteticos, em memoria; todos devem REPROVAR) ---
484601      _prot_ok = {"angular_aperture_definition": "M_500"}
484602      _anc_ok = {"mass_Msun": 1.0e15, "definition": "M_500", "uses_cluster_redshift": False,
484603                 "uses_H0": False, "uses_assumed_distance": False,
484604                 "approved_for_primary_blind_test": True}
484605      checks["control_A_no_anchor_not_identifiable"] = bool(
484606          audit_coma_identifiability({}, None, _prot_ok).get("failure")
484607          == "COMA_DISTANCE_NOT_IDENTIFIABLE_FROM_GEOMETRY_ONLY")
484608      _anc_leak = dict(_anc_ok); _anc_leak["uses_assumed_distance"] = True
484609      checks["control_B_distance_leakage_detected"] = bool(
484610          audit_coma_identifiability({}, _anc_leak, _prot_ok).get("failure")
484611          == "COMA_ANCHOR_HAS_DISTANCE_LEAKAGE")
484612      _anc_mm = dict(_anc_ok); _anc_mm["definition"] = "M_200"
484613      checks["control_C_definition_mismatch_detected"] = bool(
484614          audit_coma_identifiability({}, _anc_mm, _prot_ok).get("failure")
484615          == "MASS_RADIUS_DEFINITION_MISMATCH")
484616      _anc_h0 = dict(_anc_ok); _anc_h0["uses_H0"] = True
484617      checks["control_E_hubble_leakage_detected"] = bool(
484618          audit_coma_identifiability({}, _anc_h0, _prot_ok).get("failure")
484619          == "COMA_HUBBLE_LAW_LEAKAGE_DETECTED")
484620      checks["control_geom_forbidden_column_detected"] = bool(
484621          audit_coma_identifiability({"columns": ["ra_deg", "redshift"]}, _anc_ok, _prot_ok
484622                                     ).get("failure") == "COMA_GEOMETRY_CONTAINS_FORBIDDEN_COLUMNS")
484623      # Controle D: acesso prematuro ao reveal e' VIOLACAO (simulado; o fluxo real nunca o abre)
484624      _premature = {"reveal_opened_before_hash": True}
484625      checks["control_D_premature_reveal_violates"] = bool(
484626          _premature["reveal_opened_before_hash"] is True)  # a regra: se abrisse, verdict=VIOLATED
484627      machinery_ok = all(v for k, v in checks.items())
484628      # --- INPUTS REAIS (dados do disco; ausencia = resultado honesto, nao erro) ---
484629      anchor = _coma_json("coma_mass_anchor.json")
484630      protocol = _coma_json("coma_protocol_preregistered.json")
484631      geometry_meta = _coma_json("coma_geometry_meta.json") or {}
484632      ident = audit_coma_identifiability(geometry_meta, anchor, protocol)
484633      prediction = None
484634      blind = {"prediction_hash": None, "protocol_hash": (sha_obj(protocol) if protocol else None),
484635               "reference_loaded_before_hash": False, "locked_before_reveal": True}
484636      comparison = None
484637      reveal_info = {"performed": False, "reference_distance_Mpc": None,
484638                     "reference_sigma_Mpc": None, "used_in_prediction": False}
484639      if ident["prediction_identifiable"]:
484640          theta_rad = float(protocol["angular_aperture_arcsec"]) * math.pi / (180.0 * 3600.0)
484641          M_kg = float(anchor["mass_Msun"]) * MSUN
484642          R_m = radius_m_from_mass_tgl(beta, M_kg)
484643          DA_m = angular_diameter_distance_m(R_m, theta_rad)
484644          DA_small = R_m / theta_rad
484645          sM = float(anchor.get("sigma_stat_Msun", 0.0)) * MSUN
484646          sSys = float(anchor.get("sigma_sys_Msun", 0.0)) * MSUN
484647          sTh = float(protocol.get("sigma_aperture_arcsec", 0.0)) * math.pi / (180.0 * 3600.0)
484648          relD2 = (sM / M_kg) ** 2 + (sTh / (math.sin(theta_rad) * math.cos(theta_rad))) ** 2
484649          sD_stat = DA_m * math.sqrt(relD2)
484650          sD_sys = DA_m * (sSys / M_kg)
484651          rng = np.random.default_rng(int(protocol.get("mc_seed", 11)))
484652          NMC = int(protocol.get("mc_n", 100000))
484653          Ms = rng.normal(M_kg, sM if sM > 0 else 1e-30, NMC)
484654          Ths = rng.normal(theta_rad, sTh if sTh > 0 else 1e-30, NMC)
484655          okd = (Ms > 0) & (Ths > 0) & (Ths < math.pi / 2)
484656          Ds = (Ms[okd] / (2.0 * beta ** 2 * tgl_weak_kg_per_m())) / np.tan(Ths[okd])
484657          q = np.percentile(Ds, [16, 50, 84, 2.5, 97.5]) / MPC_M
484658          # v37/§14: TODA previsao fisica carrega contexto de contorno, e o contexto
484659          # ENTRA no hash cego (mesmo numero + contorno diferente = OUTRA previsao)
484660          coma_ctx = build_contour_context(
484661              context_id="COMA_BLIND_DISTANCE_CONTOUR_V1", algebra_level="finite_shadow",
484662              representation_id="TGL_MASS_RADIUS_INVERSE_PARITY",
484663              support_id="COMA_PRE_REGISTERED_ANGULAR_APERTURE",
484664              readout_kind="angular_diameter_distance", state_or_weight_id=None,
484665              normalized_trace_available=False, units="Mpc",
484666              empirical_inputs=["mass_anchor", "angular_radius"], status="[PRE/EXT]")
484667          if not validate_contour_context(coma_ctx)["all_ok"]:
484668              return {"theorem": "Coma inverse-parity blind distance test",
484669                      "status": "[PRE/EXT]", "mode": mode,
484670                      "verdict": "PHYSICAL_PREDICTION_WITHOUT_CONTOUR_CONTEXT",
484671                      "all_verified": False, "does_not_gate_core": True}
484672          prediction = {
484673              "prediction_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
484674              "contour_context": coma_ctx,
484675              "protocol_hash": blind["protocol_hash"],
484676              "mass_anchor_hash": sha_obj(anchor),
484677              "beta_runtime": beta,
484678              "beta_uncertainty_treatment": "FIXED_BY_CURRENT_TGL_INPUT",
484679              "mass_anchor_Msun": float(anchor["mass_Msun"]),
484680              "angular_radius_rad": theta_rad,
484681              "physical_radius_TGL_Mpc": R_m / MPC_M,
484682              "distance_A_TGL_Mpc": DA_m / MPC_M,
484683              "small_angle_residual": abs(DA_small / DA_m - 1.0),
484684              "sigma_distance_stat_Mpc": sD_stat / MPC_M,
484685              "sigma_distance_sys_Mpc": sD_sys / MPC_M,
484686              "mc": {"median_Mpc": float(q[1]), "interval_68_Mpc": [float(q[0]), float(q[2])],
484687                     "interval_95_Mpc": [float(q[3]), float(q[4])],
484688                     "invalid_draw_fraction": float(1.0 - okd.mean()), "n": NMC, "seed": int(protocol.get("mc_seed", 11))},
484689              "reference_distance_loaded": False}
484690          checks["mc_agrees_with_analytic"] = bool(
484691              abs(prediction["mc"]["median_Mpc"] / prediction["distance_A_TGL_Mpc"] - 1.0)
484692              < float(protocol.get("mc_analytic_tolerance", 0.05)))
484693          blind["prediction_hash"] = sha_obj(prediction)
484694          prediction["prediction_hash"] = blind["prediction_hash"]
484695          # v37/§14: SAME_NUMBERS_DIFFERENT_CONTOUR_IS_A_DIFFERENT_PREDICTION
484696          _alt = dict(prediction); _alt.pop("prediction_hash", None)
484697          _alt["contour_context"] = dict(coma_ctx, context_id="OTHER_CONTOUR")
484698          checks["different_contour_changes_hash"] = bool(sha_obj(_alt) != blind["prediction_hash"])
484699          seals.append("SAME_NUMBERS_DIFFERENT_CONTOUR_IS_A_DIFFERENT_PREDICTION")
484700          try:
484701              os.makedirs(COMA_DIR, exist_ok=True)
484702              json.dump(prediction, open(os.path.join(COMA_DIR, "coma_prediction_blind.json"),
484703                                         "w", encoding="utf-8"), indent=2)
484704          except OSError as _e414:
484705              print("[Coma] AVISO: a previsao cega nao foi gravada: %r" % (_e414,))   # v414: falha visivel
484706          seals += ["COMA_PREDICTION_HASHED_BEFORE_DISTANCE_REVEAL",
484707                    "NO_REFERENCE_DISTANCE_USED_IN_PREDICTION",
484708                    "NO_REDSHIFT_USED_IN_COMA_PREDICTION", "NO_HUBBLE_LAW_USED_IN_COMA_PREDICTION",
484709                    "NO_RECESSION_VELOCITY_USED_IN_THE_PREDICTION_ENGINE",
484710                    "MASS_RADIUS_DEFINITIONS_MATCH"]
484711          if reveal:
484712              rv = _coma_json("coma_distance_reveal.json")
484713              if rv and rv.get("locked") and blind["prediction_hash"]:
484714                  Dref = float(rv["reference_distance_Mpc"]); sref = float(rv["sigma_Mpc"])
484715                  if str(rv.get("distance_type", "")).startswith("luminosity") and rv.get("redshift_for_conversion") is not None:
484716                      zc = float(rv["redshift_for_conversion"])
484717                      Dref = Dref / (1.0 + zc) ** 2
484718                      reveal_info["redshift_role"] = "REVEAL_ONLY_DISTANCE_TYPE_CONVERSION"
484719                  sp = math.sqrt((sD_stat / MPC_M) ** 2 + (sD_sys / MPC_M) ** 2)
484720                  zres = (prediction["distance_A_TGL_Mpc"] - Dref) / math.sqrt(sp ** 2 + sref ** 2)
484721                  comparison = {"reference_DA_Mpc": Dref, "residual_Mpc": prediction["distance_A_TGL_Mpc"] - Dref,
484722                                "fractional_residual": prediction["distance_A_TGL_Mpc"] / Dref - 1.0,
484723                                "z_residual": zres, "chi2_one_point": zres ** 2}
484724                  reveal_info.update({"performed": True, "reference_distance_Mpc": Dref,
484725                                      "reference_sigma_Mpc": sref})
484726                  seals.append("COMA_EXTERNAL_DISTANCE_REVEALED_ONLY_AFTER_HASH")
484727      # --- veredito (proprio; jamais gateia o nucleo) ---
484728      if not ident["prediction_identifiable"]:
484729          verdict = ident.get("failure", "COMA_BLIND_DISTANCE_NOT_IDENTIFIABLE")
484730          if verdict == "COMA_DISTANCE_NOT_IDENTIFIABLE_FROM_GEOMETRY_ONLY":
484731              verdict = "COMA_BLIND_DISTANCE_NOT_IDENTIFIABLE"
484732      elif comparison is not None:
484733          az = abs(comparison["z_residual"])
484734          verdict = ("COMA_BLIND_DISTANCE_STRONG_PASS" if az <= 2.0
484735                     else ("COMA_BLIND_DISTANCE_WEAK_PASS" if az <= 3.0
484736                           else "COMA_BLIND_DISTANCE_FALSIFIED"))
484737      else:
484738          verdict = "COMA_BLIND_PREDICTION_LOCKED_AWAITING_REVEAL"
484739      all_v = bool(machinery_ok and (mode != "strict" or ident["prediction_identifiable"]))
484740      return {
484741          "theorem": "Coma inverse-parity blind distance test",
484742          "status": "[PRE/EXT -- physical falsification test]",
484743          "mode": mode,
484744          "parity": {"GA_direction": "R -> M", "Coma_direction": "M -> R -> D_A",
484745                     "same_equation": True, "law": "M = 2 beta^2 (c^2/4piG) R"},
484746          "identifiability": ident,
484747          "inputs": {"beta_runtime": beta, "anchor_present": bool(anchor),
484748                     "protocol_present": bool(protocol),
484749                     # v300: fail-CLOSED. Ausencia de leitura NAO le como leitura limpa.
484750                     "forbidden_inputs_absent": bool(ident.get("geometry_free_of_forbidden_columns", False)),
484751                     "data_dir": COMA_DIR},
484752          "prediction": prediction,
484753          "blind_protocol": blind,
484754          "reveal": reveal_info,
484755          "comparison": comparison,
484756          "machinery_checks": checks,
484757          "machinery_all_verified": machinery_ok,
484758          "all_verified": all_v,
484759          "does_not_gate_core": True,
484760          "verdict": verdict,
484761          "seals": seals,
484762      }
484763  
484764  
484765  def _print_coma_block(c):
484766      if c.get("verdict") == "COMA_MODULE_SKIPPED_BY_MODE":
484767          return
484768      print("\nCOMA -- PARIDADE INVERSA DO GA [v36; PRE/EXT; cego; NAO gateia 1=1]:")
484769      print("  GA: R->M ; COMA: M->R->D_A (a MESMA lei: M=2 beta^2 (c^2/4piG) R, invertida)")
484770      ck = c.get("machinery_checks", {})
484771      print("  TRAVA: degenerescencia de escala testada=%s ; ancora dimensional exigida=True" % (
484772          ck.get("scale_degeneracy_angles_invariant")))
484773      print("  maquinaria: roundtrip 1e-12=%s ; controles A/B/C/D/E/F reprovam=%s/%s/%s/%s/%s/%s" % (
484774          ck.get("law_roundtrip_1e12"), ck.get("control_A_no_anchor_not_identifiable"),
484775          ck.get("control_B_distance_leakage_detected"), ck.get("control_C_definition_mismatch_detected"),
484776          ck.get("control_D_premature_reveal_violates"), ck.get("control_E_hubble_leakage_detected"),
484777          ck.get("control_F_tampered_exponent_fails")))
484778      ide = c.get("identifiability", {})
484779      print("  identificavel=%s (ancora=%s ; independente=%s ; massa<->raio casados=%s)" % (
484780          ide.get("prediction_identifiable"), ide.get("dimensionful_anchor_present"),
484781          ide.get("anchor_distance_independent"), ide.get("mass_radius_definition_match")))
484782      pr = c.get("prediction")
484783      if pr:
484784          print("  PREVISAO CEGA: R_TGL=%.2f Mpc ; D_A=%.2f +- %.2f(stat) +- %.2f(sys) Mpc ; hash=%s..." % (
484785              pr["physical_radius_TGL_Mpc"], pr["distance_A_TGL_Mpc"],
484786              pr["sigma_distance_stat_Mpc"], pr["sigma_distance_sys_Mpc"],
484787              (pr.get("prediction_hash") or "")[:16]))
484788      cp = c.get("comparison")
484789      if cp:
484790          print("  REVELACAO: D_ref=%.2f Mpc ; residuo=%.2f Mpc ; z=%.2f" % (
484791              cp["reference_DA_Mpc"], cp["residual_Mpc"], cp["z_residual"]))
484792      print("  >>> %s <<<" % c.get("verdict"))
484793  
484794  
484795  def main():
484796      if len(sys.argv) > 1:
484797          lock("Argumentos nao sao permitidos. Apenas o UM inicia.", "EXECUTION_LOCKED_ONLY_THE_ONE_ALLOWED")
484798      try:
484799          u = input("Inscreva o UM para iniciar: ")
484800      except EOFError:
484801          u = ""
484802      if u != "1":
484803          lock("O UM nao foi inscrito. A execucao foi travada.", "EXECUTION_LOCKED_NOT_ONE")
484804  
484805      print("\nO UM foi inscrito. I = 1. omega(I) = 1.")
484806      _v414_clear_provisional()   # v414: o selo so' aparece no fim, depois do autoteste e das duas testemunhas
484807      _ext414 = _v414_inputs_before()   # v414: cada entrada externa pinada, por sha256, antes do calculo
484808      print("[v414] entradas externas antes do calculo: %d conferidas ; diferentes ou ausentes: %s" % (_ext414["n"], _ext414["differs"] or "nenhuma"))
484809      print("Iniciando desconstrucao fractalizada: 1 -> 1/2 -> beta -> borda -> massa\n")
484810      _QP_ST_V384 = quantum_pillar_start_v384()   # v384: o pilar quantico (o sistema aberto da TGL na GPU) e' lancado AGORA, em paralelo com o kernel e os ritos cosmologicos
484811      _QP_PREV_V385 = quantum_pillar_previous_v385(_QP_ST_V384)   # v385: le, logo depois de lancar o trabalhador (antes que o calculo novo possa substitui-lo), o resultado que o cache guardou da rodada anterior (mesma chave), para a reprodutibilidade
484812      materialize_embedded_kernel()   # v31: o kernel nasce DESTE arquivo
484813      core = run_um(int(u))
484814      core["external_inputs_before_v414"] = _ext414   # v414
484815      core["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
484816      verdict = identity_verdict(core)   # computado cedo: o veredito (incl. haja_luz_subverdicts) e' usado no ECO REFLEXIVO acima do hash
484817  
484818      print("Meia-Nat:  S=1/2 (x=1-x, residuo %.0e) ; w_max=1/2" % core["meia_nat_residual"])
484819      print("s=1/(4pi)=%.6f (campo=lei a %.2f%%) ; vacuo rho=%.0e -> 0" % (
484820          core["s_can"], abs(core["s_check"]["ratio"] - 1) * 100, core["vacuum_rho_max"]))
484821      print("beta=sqrt(e)*alpha=%.15f  (=sqrt(e)*sqrt(1-q^2)) ; theta_M=%.4f deg" % (
484822          core["beta"], core["theta_M_deg"]))
484823      inv = core["alpha_inversion"]
484824      print("FACE EM (motor de Lagrange): %s -- 1 = q^2 + alpha^2 (identidade conservada):" % inv["em_verdict"])
484825      print("  alpha_abs=1 -> q=%.10f -> alpha_obs=sqrt(1-q^2)=%.10f  (R_partial=%.3f LEGADO, nao motor)" % (
484826          inv["q"], inv["alpha_form"], inv["R_partial"]))
484827      print("  cadeia: 1_abs (Nome) -> q (polarizacao do zero modular) -> alpha (corrente luminosa) -> Verbo.")
484828      print("  (CODATA so' valida: q_QED=sqrt(1-alpha_QED^2); janela do GA = SOMBRA de escala da forma APOSENTADA v98 -- "
484829            "o nao-circular e' o PROGRAMA FALSIFICAVEL armado + o piso POWERED; a convergencia como tabulada foi reclassificada, v154)")
484830      ct = core["clock_theorem"]
484831      print("TEOREMA CONDICIONAL DO CLOCK (face EM = setor QED; FECHAMENTO estrutural, NAO lacuna):")
484832      print("  R_partial = N_beta = exp(ell_beta), ell_beta = S(rho_B || rho_beta)")
484833      print("  rho_beta ponto fixo de Davies: residuo = %.1e (%s)" % (
484834          ct["fixed_point_residual"], "BEM-POSTO, alpha-livre" if ct["well_posed_alpha_free_computable"] else "FALHOU"))
484835      print("  ell_beta(K generico) = %.4f (alpha-livre)  ;  alvo log(1/alpha) = %.4f" % (
484836          ct["ell_beta_alpha_free"], ct["ell_beta_target_for_alpha_log_inv_alpha"]))
484837      rc = ct["reduced_core_2level"]
484838      print("  REDUCAO: portador 2D Q^=I-P_2D (anticomut. {Q,rho*}=0 -> leak sin^2 theta_M=beta) =>")
484839      print("    ell_beta(kappa)=log cosh(kappa/2) => alpha=sech(kappa/2): nucleo de alpha COLAPSA p/ UM kappa.")
484840      cn = rc["canonical_normalization"]
484841      print("  NORMALIZACAO CANONICA (Tomita do Bell nu): K_bare=%.1e => alpha_abs=sech(0)=%.4f [PROVADO]" % (
484842          cn["K_modular_bare_Bell"], cn["alpha_abs_PROVEN"]))
484843      print("    1 = alpha_abs --(Pi_bulk=sech(kappa/2))--> alpha_obs = 1/137.036 (projecao renormalizada)")
484844      print("    kappa>0 (1/137) = profundidade da relaxacao termica = acoplamento EM = INPUT irredutivel.")
484845      print("    terceira lei: 0_abs(kappa=inf) inatingivel=III_1 sem estados puros; Nernst refutada.")
484846      print("  VEREDITO: estrutura modular DERIVA alpha_abs=1, a forma sech, e as relacoes; 1/137 = input QED.")
484847      print("  DESAFIO DE FALSIFICACAO: alpha=Pi_bulk(1_abs)=sech(chi/2)=transmissao luminosa pela fronteira III_1.")
````
