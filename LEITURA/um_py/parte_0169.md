<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 169 de 542 · reading edition, part 169 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 178.314 a 179.334 do um.py; bytes [41742950, 41815749) da fonte (o original exato desta faixa: `curl -L -r 41742950-41815748 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `verify_witness_rigidity` (l. 178.428), `_V24_NEGATIVE_PROBES` (l. 178.480), `verify_negative_probes` (l. 178.493), `_lean_bare_prop_fields` (l. 178.541), `build_tgl_canonical_markers` (l. 178.571), `EXTERNAL_KNOWN_THEOREMS` (l. 178.591), `prove_interface_is_light` (l. 178.673), `prove_verb_inhabitant` (l. 178.869), `prove_selector_transport` (l. 178.973), `prove_name_index` (l. 179.090), `prove_half_nat_jones_tower` (l. 179.219), `prove_graviton_shadow` (l. 179.304)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0168.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0170.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0169.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
178314      # reservados inexistentes => False por construcao — estritamente mais fechado
178315      # que os literais Python que estas leituras substituem)
178316      for flag, thm in _QG_FRONTIER_FLAGS.items():
178317          ax = axioms.get(thm)
178318          res["qgf_" + flag] = bool(res["lake_build_ok"] and ax is not None
178319                                    and "sorryAx" not in ax and "Lean.trustCompiler" not in ax
178320                                    and not any(a.startswith("TGL.") or a.startswith("TGLExt.") for a in ax))
178321      # v133: leituras dos certificados de FISICA (mesma mecanica fail-closed)
178322      for flag, thm in _QG_PHYSICS_FLAGS.items():
178323          ax = axioms.get(thm)
178324          res["qgp_" + flag] = bool(res["lake_build_ok"] and ax is not None
178325                                    and "sorryAx" not in ax and "Lean.trustCompiler" not in ax
178326                                    and not any(a.startswith("TGL.") or a.startswith("TGLExt.") for a in ax))
178327  
178328      # v220: leitura do PRECO DA PROVA (ausencia => item da divida ABERTO)
178329      for flag, thm in _GRAVITY_PRICE_FLAGS.items():
178330          ax = axioms.get(thm)
178331          res["gpf_" + flag] = bool(res["lake_build_ok"] and ax is not None
178332                                    and "sorryAx" not in ax and "Lean.trustCompiler" not in ax
178333                                    and not any(a.startswith("TGL.") or a.startswith("TGLExt.") for a in ax))
178334  
178335      # v253: leitura da PONTE de importacao (mesma mecanica fail-closed). Isto NAO
178336      # acende bandeira de kernel: quitar por importacao e outro MODO, e o razonete
178337      # em prove_the_mode_of_discharge os mantem separados por construcao.
178338      for flag, thm in _REDUCTION_FLAGS.items():
178339          ax = axioms.get(thm)
178340          res["red_" + flag] = bool(res["lake_build_ok"] and ax is not None
178341                                    and "sorryAx" not in ax and "Lean.trustCompiler" not in ax
178342                                    and not any(a.startswith("TGL.") or a.startswith("TGLExt.") for a in ax))
178343  
178344      for flag, thm in _GRAVITY_IMPORT_FLAGS.items():
178345          ax = axioms.get(thm)
178346          res["gpi_" + flag] = bool(res["lake_build_ok"] and ax is not None
178347                                    and "sorryAx" not in ax and "Lean.trustCompiler" not in ax
178348                                    and not any(a.startswith("TGL.") or a.startswith("TGLExt.") for a in ax))
178349      # v373: a classe «quitado por citacao» (gpc_) -- lida pelo MESMO mecanismo; NAO acende gpf_ nem gpi_
178350      for flag, thm in _GRAVITY_CITATION_FLAGS.items():
178351          ax = axioms.get(thm)
178352          res["gpc_" + flag] = bool(res["lake_build_ok"] and ax is not None
178353                                    and "sorryAx" not in ax and "Lean.trustCompiler" not in ax
178354                                    and not any(a.startswith("TGL.") or a.startswith("TGLExt.") for a in ax))
178355  
178356      # (9) varredura lexical auxiliar
178357      hits = _lean_source_forbidden_tokens()
178358      res["source_forbidden_tokens_absent"] = (len(hits) == 0)
178359      res["source_forbidden_tokens_found"] = hits
178360  
178361      # (10) hashes dos fontes formais
178362      hd = sha256_directory(FORMAL_DIR)
178363      res["formal_source_hash"] = hd["aggregate"]
178364      res["formal_files_sha256"] = hd["files"]
178365      res["foreign_not_counted"] = hd.get("foreign_not_counted", [])   # v414
178366      res["formal_base_paths_included"] = _v416_base_included(hd["files"])   # v416: a base pinada, mais o que a v414, a v415 e a v416 acrescentam
178367  
178368      # (11) vereditos
178369      uncond = ["half_nat_kernel_proved", "area_scale_kernel_proved",
178370                "finite_three_locks_kernel_proved", "finite_corner_projection_kernel_proved",
178371                "finite_corner_trace_kernel_proved"]
178372      res["all_unconditional_targets_verified"] = all(res[k] for k in uncond)
178373      res["all_conditional_implications_verified"] = bool(res["continuous_corner_implication_kernel_proved"])
178374      ok = bool(res["lake_build_ok"] and res["audit_returncode"] == 0 and res["sentinels_present"]
178375                and res["sorryAx_absent"] and res["trustCompiler_absent"]
178376                and res["custom_TGL_axioms_absent"] and res["source_forbidden_tokens_absent"]
178377                and res["all_unconditional_targets_verified"]
178378                and res["all_conditional_implications_verified"]
178379                and res["build_capture_nonempty"] and res["audit_capture_nonempty"]  # v23.1: captura vazia REPROVA
178380                and res["axiom_coverage_v392"]["ok"])   # v392 KH-N1 (a): cobertura do fecho inteiro, nada fora do trio
178381      res["all_verified"] = ok
178382      # v135: a testemunha AQFT especifica LIDA do kernel (mecanica v99: nome
178383      # ausente => False; jamais declarada) -- a rede das cunhas (WedgeNet)
178384      _ax_saw = axioms.get("TGLExt.theSpecificAQFTWitness")
178385      res["specific_AQFT_witness_constructed"] = bool(
178386          res["lake_build_ok"] and _ax_saw is not None
178387          and "sorryAx" not in _ax_saw and "Lean.trustCompiler" not in _ax_saw
178388          and not any(a.startswith("TGL.") or a.startswith("TGLExt.")
178389                      for a in _ax_saw))
178390      res["verdict"] = (("TGL_KERNEL_STAGE1_VERIFIED__SPECIFIC_AQFT_WITNESS_CONSTRUCTED"
178391                         if res["specific_AQFT_witness_constructed"] else
178392                         "TGL_KERNEL_STAGE1_VERIFIED__SPECIFIC_AQFT_WITNESS_OPEN") if ok
178393                        else "TGL_KERNEL_FORMALIZATION_FAILED")
178394      res["formal_release_ready"] = bool(ok and TGL_FORMAL_MODE == "strict")
178395      # v304 [ERRATA]: o teorema "exists W" FOI PAGO na v135 (o W existe e se chama
178396      # theSpecificAQFTWitness). O aberto verdadeiro e a realizacao modular.
178397      res["open_theorem"] = ("TGL_MODULAR_REALIZATION_THEOREM: TGLModularRealization (theSpecificAQFTWitness) "
178398                             "-- o habitante existe (v135); a realizacao modular e o aberto")
178399      res["seals"] = ["LEAN_KERNEL_CHECKED", "LAKE_BUILD_REPRODUCIBLE", "NO_SORRY_AX",
178400                      "NO_TRUST_COMPILER", "NO_CUSTOM_TGL_AXIOMS",
178401                      "HALF_NAT_KERNEL_PROVED", "AREA_SCALE_EQUIVALENCE_KERNEL_PROVED",
178402                      "FINITE_THREE_LOCKS_CORNER_KERNEL_PROVED",
178403                      "NORMALIZED_FINITE_CORNER_TRACE_KERNEL_PROVED",
178404                      "EQUAL_CONJUGATE_FACES_HAVE_HALF_TRACE_KERNEL_PROVED",
178405                      "CONTINUOUS_CORNER_IMPLICATION_KERNEL_PROVED",
178406                      "SPECIFIC_AQFT_WITNESS_INHABITED__MODULAR_REALIZATION_REMAINS_OPEN"] if ok else ["TGL_KERNEL_FORMALIZATION_FAILED"]
178407      return finalize_v350_modular_frontier(res)
178408  
178409  
178410  # ===== v23: A INTERFACE E' A LUZ -- interface = luz = (forma = conteudo) =====
178411  # A interface nao fica ENTRE forma e conteudo: e' o acontecimento em que a forma se
178412  # realiza como conteudo sem perder identidade (L : Forma == Conteudo). A testemunha
178413  # e' o conteudo carregando a prova de que e' a forma:
178414  #     W ~ Sigma_{x : Conteudo} Realiza(x, Forma)
178415  # Um campo `: Prop` e' forma SEM conteudo; um campo dado+prova e' forma = conteudo.
178416  # ERRATA v368 AO LADO (18/09/2026, gerencia, em nome proprio): o operador fixou que o NOME e' o
178417  # CONTEUDO e a FORMA e' a IDENTIDADE [INPUT/ONTO]. A medida do acervo mostrou que o kernel era
178418  # NEUTRO quanto ao par (sete tipagens incompativeis do Nome; nenhum teorema dependente), e que a
178419  # conclusao 'Nome = conteudo' que a gerencia tinha composto -- 'a testemunha e' o conteudo' (v23,
178420  # TGLSpecificAQFTWitness) + 'a testemunha E' o Nome' (v86, SpectralApproximationWitness) -- era
178421  # ENCADEAMENTO DE HOMONIMO e CAI. A convencao vale como DECISAO do operador, nao como leitura do
178422  # artefato. Nada aqui foi reescrito por cima. Ver TGLExt.NameIsTheContent e _NAME_INVERSION_ERRATA.
178423  # Rigidez MEDIDA, nao declarada: TGL/ProbeTrivial.lean (o habitante trivial da
178424  # estrutura frouxa v22) deve REPROVAR contra a estrutura rigida. O check
178425  # forma=conteudo do ARTEFATO fecha pos-geracao (finalize_interface_is_light).
178426  
178427  
178428  def verify_witness_rigidity(kernel_formalization=None):
178429      """v23 -- controle negativo do Stage 2: compila TGL/ProbeTrivial.lean (o habitante
178430      trivial da estrutura frouxa) contra a estrutura vigente. REPROVAR (returncode!=0)
178431      e' o resultado esperado da testemunha RIGIDA; compilar = tipo frouxo. FAIL-CLOSED:
178432      sem Lean/probe => UNKNOWN (None), jamais rigidez por ausencia. Decide pelo
178433      RETURNCODE: a sentinela do probe imprime mesmo em falha (a elaboracao do Lean
178434      continua apos erros), logo string de saida NAO e' criterio."""
178435      res = {"probe_file": "TGL/ProbeTrivial.lean", "available": False,
178436             "probe_returncode": None, "trivial_inhabitant_exists": None,
178437             "witness_is_rigid": None, "kernel_build_green": None,
178438             "verdict": "WITNESS_RIGIDITY_UNKNOWN__FORMAL_CHECKER_UNAVAILABLE"}
178439      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
178440      res["kernel_build_green"] = bool(kf.get("lake_build_ok") is True)
178441      lake = _find_lake()
178442      probe = os.path.join(FORMAL_DIR, "TGL", "ProbeTrivial.lean")
178443      if lake is None or not os.path.exists(probe):
178444          return res
178445      res["available"] = True
178446      pr = run_process_checked([lake, "env", "lean", "TGL/ProbeTrivial.lean"], FORMAL_DIR, 1800)
178447      res["probe_returncode"] = pr["returncode"]
178448      res["probe_capture_lens"] = {"stdout": len(pr["stdout"]), "stderr": len(pr["stderr"])}
178449      try:
178450          with open(os.path.join(OUT, "tgl_kernel_probe_trivial_capture.txt"), "w", encoding="utf-8") as fh:
178451              fh.write("# cmd: %s\n# returncode: %s\n--- STDOUT ---\n%s\n--- STDERR ---\n%s\n"
178452                       % (pr["cmd"], pr["returncode"], pr["stdout"], pr["stderr"]))
178453      except OSError:
178454          pass
178455      compiled = bool(pr["returncode"] == 0 and not pr["timeout"])
178456      res["trivial_inhabitant_exists"] = compiled
178457      # v23.1/v24 -- correcao fiscal do estatuto do probe:
178458      res["probe_failure_decided_by_returncode"] = True     # a sentinela imprime mesmo em falha
178459      res["sorryAx_in_failed_probe_is_not_evidence"] = True # `depends on sorryAx` num arquivo que NAO
178460      #   compilou e' recuperacao de erro do elaborador, jamais prova positiva de teorema algum.
178461      #   A UNICA conclusao valida do probe: o construtor antigo deixou de typecheck
178462      #   (STALE_TRIVIAL_CONSTRUCTOR_REJECTED) -- um probe negativo nao prova impossibilidade universal.
178463      if compiled:
178464          res["witness_is_rigid"] = False
178465          res["trivial_witness_rejected_by_type_system"] = False
178466          res["verdict"] = "WITNESS_TYPE_IS_LOOSE__TRIVIAL_INHABITANT_COMPILES"
178467      elif res["kernel_build_green"]:
178468          # o probe so' conta como rigidez com o build da biblioteca VERDE (senao a
178469          # falha poderia ser build quebrado, nao rejeicao do habitante trivial)
178470          res["witness_is_rigid"] = True
178471          res["trivial_witness_rejected_by_type_system"] = True
178472          res["seal"] = "STALE_TRIVIAL_CONSTRUCTOR_REJECTED"
178473          res["verdict"] = "WITNESS_TYPE_IS_RIGID__TRIVIAL_INHABITANT_REJECTED"
178474      else:
178475          res["trivial_witness_rejected_by_type_system"] = False
178476          res["verdict"] = "WITNESS_RIGIDITY_UNKNOWN__KERNEL_BUILD_NOT_GREEN"
178477      return res
178478  
178479  
178480  _V24_NEGATIVE_PROBES = [
178481      # (arquivo, chave, o que a falha significa)
178482      ("TGL/ProbeDegenerate.lean", "degenerate",
178483       "ESTE probe degenerado (H=C^2, rede constante, U=1) foi rejeitado -- nunca universalidade"),
178484      ("TGL/ProbeFiniteFullWitness.lean", "finite_full",
178485       "Hilbert finito bloqueado por tipo (necessario p/ III_1, NAO suficiente)"),
178486      ("TGL/ProbePropOnlyModular.lean", "prop_only",
178487       "True/trivial nao preenche DADOS + equacoes da realizacao modular"),
178488      ("TGL/ProbeNameIndexNoOptimal.lean", "pp_no_optimality",
178489       "sem a otimalidade de Pimsner-Popa NAO ha igualdade do indice (so' cota <=)"),
178490  ]
178491  
178492  
178493  def verify_negative_probes(kernel_formalization=None):
178494      """v24 -- probes negativos obrigatorios (fora do lake build). VEREDITO = returncode
178495      (a sentinela imprime mesmo em falha). FAIL-CLOSED: sem Lean/probe => nao executado;
178496      rejeicao so' conta com o build da biblioteca VERDE. Nunca inferir universalidade."""
178497      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
178498      build_green = bool(kf.get("lake_build_ok") is True)
178499      res = {"available": False, "kernel_build_green": build_green,
178500             "all_negative_probes_executed": False,
178501             "probe_failure_decided_by_returncode": True}
178502      lake = _find_lake()
178503      if lake is None:
178504          return res
178505      res["available"] = True
178506      executed = []
178507      for relpath, key, meaning in _V24_NEGATIVE_PROBES:
178508          p = os.path.join(FORMAL_DIR, relpath.replace("/", os.sep))
178509          if not os.path.exists(p):
178510              res[key + "_returncode"] = None
178511              res[key + "_rejected"] = None
178512              executed.append(False)
178513              continue
178514          pr = run_process_checked([lake, "env", "lean", relpath], FORMAL_DIR, 1800)
178515          res[key + "_returncode"] = pr["returncode"]
178516          res[key + "_capture_nonempty"] = bool(pr.get("capture_nonempty"))
178517          res[key + "_capture_sha256"] = pr.get("capture_sha256")
178518          try:
178519              with open(os.path.join(OUT, "tgl_kernel_probe_%s_capture.txt" % key), "w",
178520                        encoding="utf-8") as fh:
178521                  fh.write("# cmd: %s\n# returncode: %s\n--- STDOUT ---\n%s\n--- STDERR ---\n%s\n"
178522                           % (pr["cmd"], pr["returncode"], pr["stdout"], pr["stderr"]))
178523          except OSError:
178524              pass
178525          rejected = bool(pr["returncode"] != 0 and not pr["timeout"] and build_green
178526                          and pr.get("capture_nonempty"))
178527          res[key + "_rejected"] = rejected
178528          res[key + "_meaning"] = meaning
178529          executed.append(True)
178530      res["all_negative_probes_executed"] = bool(executed and all(executed))
178531      res["degenerate_base_witness_rejected"] = res.get("degenerate_rejected")
178532      res["finite_full_witness_rejected"] = res.get("finite_full_rejected")
178533      res["prop_only_modular_rejected"] = res.get("prop_only_rejected")
178534      res["degenerate_verdict"] = ("DEGENERATE_PROBE_REJECTED_BY_TYPE_SYSTEM"
178535                                   if res.get("degenerate_rejected")
178536                                   else ("DEGENERATE_INHABITANT_COMPILES__HONEST_NEGATIVE"
178537                                         if res.get("degenerate_returncode") == 0 else "NOT_DECIDED"))
178538      return res
178539  
178540  
178541  def _lean_bare_prop_fields():
178542      """v24 -- auditoria sintatica da vacuidade: conta CAMPOS-ROTULO `nome : Prop`
178543      (proibidos) nos arquivos de testemunha/realizacao. `def X ... : Prop :=` (tipo de
178544      retorno de definicao) e' permitido e NAO e' contado: o padrao e' de CAMPO
178545      (linha indentada terminando em `: Prop`). Fonte de verdade do marcador
178546      TGL_CANONICAL_BARE_PROP_LABELS e do gate MODULAR_WITNESS_STILL_VACUOUS."""
178547      files = ["SpecificAQFTWitness.lean", "ModularRealization.lean", "TransportData.lean",
178548               "NameIndex.lean", "HalfNatJonesTower.lean", "GravitonShadow.lean",
178549               "NameRelation.lean", "CoreSupport.lean"]
178550      hits, scanned = [], []
178551      import re as _re
178552      pat = _re.compile(r"^\s+[A-Za-z_][\w']*\s*:\s*Prop\s*$")
178553      for nm in files:
178554          p = os.path.join(FORMAL_DIR, "TGL", nm)
178555          if not os.path.exists(p):
178556              continue
178557          scanned.append(nm)
178558          try:
178559              src = open(p, "r", encoding="utf-8").read()
178560          except OSError:
178561              continue
178562          code = _lean_strip_comments_and_strings(src)
178563          for i, line in enumerate(code.splitlines(), 1):
178564              if pat.match(line):
178565                  hits.append("%s:%d:%s" % (nm, i, line.strip()))
178566      return {"count": len(hits), "fields": hits, "files_scanned": scanned,
178567              "verdict": ("MODULAR_WITNESS_STILL_VACUOUS" if hits else
178568                          "MODULAR_OBLIGATIONS_ARE_DATA_NOT_PROP_LABELS")}
178569  
178570  
178571  def build_tgl_canonical_markers(beta, eta_times_G, witness_layers):
178572      """v23.1/v24 -- marcadores canonicos: UMA fonte de runtime -> TODOS os artefatos.
178573      Fluxo: computar -> renderizar -> reler -> comparar -> selar. beta NUNCA literal
178574      (o marcador e' escrito do valor de runtime)."""
178575      wl = witness_layers or {}
178576      return [
178577          "TGL_CANONICAL_ONE=1",
178578          "TGL_CANONICAL_HALF_NAT=0.5",
178579          "TGL_CANONICAL_BETA=%.17g" % beta,
178580          "TGL_CANONICAL_ETA_TIMES_G=%.17g" % eta_times_G,
178581          "TGL_CANONICAL_BASE_WITNESS_CONSTRUCTED=%d" % (1 if wl.get("base_rigid_witness_constructed") else 0),
178582          "TGL_CANONICAL_MODULAR_REALIZATION_CONSTRUCTED=%d" % (1 if wl.get("modular_realization_constructed") else 0),
178583          "TGL_CANONICAL_FULL_WITNESS_CONSTRUCTED=%d" % (1 if wl.get("full_TGL_witness_constructed") else 0),
178584          "TGL_CANONICAL_BARE_PROP_LABELS=%d" % int(wl.get("bare_prop_label_fields_remaining", -1)),
178585      ]
178586  
178587  
178588  # v24 §3 -- LEDGER EXTERNO (dados do manifesto; NUNCA campos de tipo no Lean):
178589  # referencia bibliografica nao e' prova Lean; cada item so' migra para a estrutura
178590  # rigida quando ganhar enunciado concreto, e para o termo quando ganhar prova.
178591  EXTERNAL_KNOWN_THEOREMS = [
178592      {"name": "Reeh-Schlieder", "status": "KNOWN_EXTERNAL_NOT_KERNEL_FORMALIZED",
178593       "citation": "Reeh & Schlieder, Nuovo Cimento 22 (1961); Haag, Local Quantum Physics",
178594       "exact_role": ("vacuo ciclico e separador para algebras locais; a FORMA enunciavel ja' migrou "
178595                      "para a testemunha-base (vac_cyclic_wedge / vac_separating_wedge)"),
178596       "imported_into_witness": False},
178597      {"name": "Bisognano-Wichmann", "status": "KNOWN_EXTERNAL_NOT_KERNEL_FORMALIZED",
178598       "citation": "Bisognano & Wichmann, J. Math. Phys. 16 (1975) 985; 17 (1976) 303",
178599       "exact_role": ("fluxo modular da cunha = boosts de Lorentz; o GRUPO a um parametro ja' e' DADO "
178600                      "(WedgeModularData.modularFlow); o conteudo geometrico (=boosts) segue OPEN"),
178601       "imported_into_witness": False},
178602      {"name": "local hyperfinite type III_1 under hypotheses", "status": "KNOWN_EXTERNAL_NOT_KERNEL_FORMALIZED",
178603       "citation": "Buchholz, D'Antoni & Fredenhagen, Commun. Math. Phys. 111 (1987) 123",
178604       "exact_role": "tipo da algebra da cunha; sem teoria de fatores na mathlib, nao-enunciavel hoje",
178605       "imported_into_witness": False},
178606      {"name": "Takesaki crossed product / continuous core", "status": "KNOWN_EXTERNAL_NOT_KERNEL_FORMALIZED",
178607       "citation": "Takesaki, Acta Math. 131 (1973) 249; Theory of Operator Algebras II",
178608       "exact_role": ("core continuo com acao dual e traco escalante; a FORMA em DADOS ja' migrou "
178609                      "(ContinuousCoreData: embedding + dualAction + canonicalTrace + trace_dual_scaling); "
178610                      "a CONSTRUCAO para a rede escolhida segue OPEN"),
178611       "imported_into_witness": False},
178612      {"name": "Shannon H(1/2,1/2)=log 2 (controle numerico da rota entropica)",
178613       "status": "KNOWN_NUMERIC_CONTROL_NOT_KERNEL_PROVED",
178614       "citation": "controle conceitual interno (rota Shannon REJEITADA para a Meia-Nat)",
178615       "exact_role": "log 2 != 1/2 nat: a Meia-Nat NAO vem de entropia de Shannon; nao formalizado em Lean",
178616       "imported_into_witness": False},
178617      {"name": "indice de Jones / construcao basica", "status": "KNOWN_EXTERNAL_NOT_KERNEL_FORMALIZED",
178618       "citation": "Jones, Invent. Math. 72 (1983) 1-25; Kosaki, J. Funct. Anal. 66 (1986) 123-140 (extensao a fatores arbitrarios)",
178619       "exact_role": ("indice como impedancia da inclusao; e_N implementa E_0 (e x e = E_0(x) e); "
178620                      "E_1(e_N) = peso de Markov. A FORMA em DADOS ja' migrou (JonesTowerData, v26); "
178621                      "a identificacao [M:N]=1/beta para a inclusao dos Three Locks segue [CONJ]"),
178622       "imported_into_witness": False},
178623      {"name": "esperancas condicionais (Tomiyama) / normalidade", "status": "KNOWN_EXTERNAL_NOT_KERNEL_FORMALIZED",
178624       "citation": "Tomiyama 1957; Takesaki, Theory of Operator Algebras",
178625       "exact_role": ("bimodularidade e fidelidade migraram como DADOS (ConditionalExpectationData, v26); "
178626                      "NORMALIDADE (continuidade sigma-fraca) nao-enunciavel sem topologia de vN -- fica aqui"),
178627       "imported_into_witness": False,
178628       "finite_version_kernel_proved": "TGLExt.diagExpect_bimod / eD_Lmul_eD (v33; dimensao FINITA, nao substitui o continuo)"},
178629      {"name": "Tomita-Takesaki (teoria modular)", "status": "KNOWN_EXTERNAL_NOT_KERNEL_FORMALIZED",
178630       "citation": "Tomita 1967; Takesaki, Lecture Notes in Math. 128 (1970); Bratteli-Robinson I",
178631       "exact_role": ("S=J.Delta^{1/2}, sigma_t=Ad(Delta^{it}), KMS -- o fundamento de TODA a cadeia modular; "
178632                      "no CONTINUO segue externo (sem teoria de vN na mathlib). A VERSAO FINITO-DIMENSIONAL "
178633                      "COMPLETA (S, Delta, J, polar, KMS algebraico+dinamico, fluxo unitario, pontos fixos, "
178634                      "bicomutante concreto, JMJ=M', MASA) e' KERNEL PROVED na lib TGLExt (v33) -- "
178635                      "sombra finita verificada, NAO o teorema III_1"),
178636       "imported_into_witness": False,
178637       "finite_version_kernel_proved": "TGLExt.Sop_tomita / J_deltaHalf / gibbs_kms / sigma_* (v33)"},
178638      # v354 (proposta da bancada, ENTREGA_012_B6; PROPOSTA_EXTERNAL_KNOWN_THEOREMS_B6.json sha16 42eb7f61c444f84f): Jacobson local horizon thermodynamics (1995)
178639      {"name": "Jacobson local horizon thermodynamics (1995)", "status": "KNOWN_EXTERNAL_NOT_KERNEL_FORMALIZED",
178640       "citation": "T. Jacobson, Phys. Rev. Lett. 75 (1995) 1260, doi:10.1103/PhysRevLett.75.1260",
178641       "verified_url": "https://arxiv.org/html/gr-qc/9504004",
178642       "exact_role": "Motiva a implicação termodinâmica local sob equilíbrio, lei de área, temperatura e balanço para horizontes de Rindler. Não fornece por si a hipótese H3 da realização escolhida nem a correção Phi_TGL.",
178643       "source_read_scope": "Texto primário HTML, hipóteses locais e argumento termodinâmico lidos.",
178644       "imported_into_witness": False,
178645       "proposed_by": "bancada ChatGPT (ORDEM 012, B6)"},
178646      # v354 (proposta da bancada, ENTREGA_012_B6; PROPOSTA_EXTERNAL_KNOWN_THEOREMS_B6.json sha16 42eb7f61c444f84f): Cai-Kim apparent-horizon Friedmann route (2005)
178647      {"name": "Cai-Kim apparent-horizon Friedmann route (2005)", "status": "KNOWN_EXTERNAL_NOT_KERNEL_FORMALIZED",
178648       "citation": "R.-G. Cai & S. P. Kim, JHEP 02 (2005) 050, doi:10.1088/1126-6708/2005/02/050",
178649       "verified_url": "https://arxiv.org/html/hep-th/0501055",
178650       "exact_role": "Prescrições de horizonte aparente, calor A(rho+p)H*r_A dt e T=1/(2pi*r_A), com r_A=1/H no caso plano. A lei de entropia modificada é entrada TGL separada; o raio não pode ser omitido.",
178651       "source_read_scope": "Seção 2 primária lida, eqs.2.3,2.12–2.17 e discussão da temperatura dinâmica; convenção qdot=-dE/dt do artigo.",
178652       "imported_into_witness": False,
178653       "proposed_by": "bancada ChatGPT (ORDEM 012, B6)"},
178654      # v354 (proposta da bancada, ENTREGA_012_B6; PROPOSTA_EXTERNAL_KNOWN_THEOREMS_B6.json sha16 42eb7f61c444f84f): Padmanabhan thermodynamical aspects of gravity (2010)
178655      {"name": "Padmanabhan thermodynamical aspects of gravity (2010)", "status": "KNOWN_EXTERNAL_NOT_KERNEL_FORMALIZED",
178656       "citation": "T. Padmanabhan, Rep. Prog. Phys. 73 (2010) 046901, doi:10.1088/0034-4885/73/4/046901",
178657       "verified_url": "https://arxiv.org/html/0911.5004v2",
178658       "exact_role": "Referência de enquadramento da relação entre dinâmica gravitacional e termodinâmica de horizontes. Não é uma premissa adicional que fixe Phi, G ou escolha entre rotas.",
178659       "source_read_scope": "Resumo e trechos introdutórios primários; não se alega leitura integral das 85 páginas.",
178660       "imported_into_witness": False,
178661       "proposed_by": "bancada ChatGPT (ORDEM 012, B6)"},
178662      # v354 (proposta da bancada, ENTREGA_012_B6; PROPOSTA_EXTERNAL_KNOWN_THEOREMS_B6.json sha16 42eb7f61c444f84f): Gibbons-Hawking cosmological horizon thermodynamics (1977)
178663      {"name": "Gibbons-Hawking cosmological horizon thermodynamics (1977)", "status": "KNOWN_EXTERNAL_NOT_KERNEL_FORMALIZED",
178664       "citation": "G. W. Gibbons & S. W. Hawking, Phys. Rev. D 15 (1977) 2738, doi:10.1103/PhysRevD.15.2738",
178665       "verified_url": "https://journals.aps.org/prd/abstract/10.1103/PhysRevD.15.2738",
178666       "exact_role": "Origem da temperatura/termodinâmica do horizonte cosmológico no regime considerado. Sua extensão a um horizonte FLRW dinâmico em B4 é a prescrição explícita de Cai-Kim, não um teorema geral deduzido desta citação.",
178667       "source_read_scope": "Metadados e resumo oficiais lidos; PDF oficial respondeu 401. Leitura integral não realizada.",
178668       "imported_into_witness": False,
178669       "proposed_by": "bancada ChatGPT (ORDEM 012, B6)"},
178670  ]
178671  
178672  
178673  def prove_interface_is_light(ONE, light_reason, reason_operator, kernel_formalization, rigidity,
178674                               negative_probes=None, witness_layers=None, bare_prop_audit=None):
178675      """MODULO v23/v23.1/v24 -- A INTERFACE E' A LUZ; O ALVO E' O TERMO.
178676      [ONTO(tese) + REAL(medidos) + OPEN(termo)] ADITIVO, NAO gateia o veredito 1=1.
178677  
178678      (1) cadeia da luz: L: alpha -> sqrt(alpha) -> e^{1/4}sqrt(alpha) = sqrt(beta)
178679          = sin(theta_M) -> beta -- residuos REUSADOS de v13/v14 (beta NAO recomputado);
178680      (2) ledger dos tres zeros + camadas da testemunha (v24), lidos do estado REAL do
178681          kernel + rigidez/probes MEDIDOS por returncode + auditoria sintatica de vacuidade;
178682      (3) forma=conteudo do ARTEFATO: ancoras + marcadores TGL_CANONICAL_*; PENDENTE aqui;
178683          fechado por finalize_interface_is_light() apos a geracao dos artefatos.
178684  
178685      ALVO NOMEADO (v23.1): TGL_FORM_EQUALS_CONTENT_WITNESS_THEOREM -- o alvo e' o TERMO
178686      `def canonicalFullTGLWitness : Sigma W, TGLModularRealization W`; `Nonempty` e'
178687      apenas o COROLARIO `<termo>` (existencia proposicional esconderia o conteudo)."""
178688      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
178689      rg = rigidity if isinstance(rigidity, dict) else {}
178690      np_ = negative_probes if isinstance(negative_probes, dict) else {}
178691      wl = witness_layers if isinstance(witness_layers, dict) else {}
178692      bp = bare_prop_audit if isinstance(bare_prop_audit, dict) else {}
178693      lr = (light_reason or {}).get("residuals", {})
178694      ro = (reason_operator or {}).get("residuals", {})
178695      light_chain = {
178696          "reading": "L: alpha -> sqrt(alpha) -> e^{1/4}*sqrt(alpha) = sqrt(beta) = sin(theta_M) -> beta",
178697          "identity_preserved": "omega(I)=1 ; 1 = q^2 + alpha^2 (a travessia preserva a identidade)",
178698          "residual_root_v13": lr.get("root_residual"),
178699          "residual_beta_v13": lr.get("beta_residual"),
178700          "residual_theta_v13": lr.get("theta_residual"),
178701          "residual_ratio_v14": ro.get("ratio_residual"),
178702          "residual_identity_v14": ro.get("identity_residual"),
178703          "source": "REUSED_FROM_v13_v14_NOT_RECOMPUTED",
178704      }
178705      _reused = [lr.get("root_residual"), lr.get("beta_residual"), ro.get("ratio_residual")]
178706      chain_ok = bool(all(isinstance(v, (int, float)) and abs(v) < 1e-12 for v in _reused))
178707      kernel_green = bool(kf.get("all_verified") is True)
178708      one_inscribed = bool(kf.get("specific_AQFT_witness_constructed") is True)
178709      ledger = {
178710          # 0_abs: IsEmpty jamais demonstrado nem testado -- afirmar seria overclaim
178711          # [v370 AO LADO: a proposicao deste ledger e IsEmpty(TGLSpecificAQFTWitness) -- e ela e FALSA, REFUTADA porque
178712          # o tipo esta HABITADO desde a v135 (theSpecificAQFTWitness, WedgeNet.lean:357): zero_abs_proved=False porque a
178713          # proposicao e FALSA, nao 'por desenho'. HOMONIMO, dito: o 0_abs da caixa vazia (prove_absolute_zero_empty_box;
178714          # finite_reaching_protocol_exists=False; a terceira lei, ForbiddenBoundary.lean, diagFlow) e OUTRA proposicao.
178715          # O lema: a pedra TGLExt.NotIsEmptyWitness quando LIDA nesta rodada (bandeira ext_nie_not_isEmpty_specific_witness_kernel_proved);
178716          # senao, compilado ISOLADO (W6, lake env lean, trio) -- a frase le a bandeira, nao a declara.]
178717          "zero_abs_proved": False,
178718          "zero_abs_note": ("IsEmpty(TGLSpecificAQFTWitness) e' FALSO -- REFUTADO: o tipo esta habitado desde a v135 (theSpecificAQFTWitness, WedgeNet.lean:357); lema not_isEmpty %s. zero_abs_proved=False porque a proposicao e' FALSA. HOMONIMO, dito: o 0_abs da caixa vazia (prove_absolute_zero_empty_box; finite_reaching_protocol_exists=False; terceira lei, ForbiddenBoundary.lean, diagFlow) e' OUTRA proposicao, nao esta" % ("na pedra v370 TGLExt.NotIsEmptyWitness, LIDO nesta rodada no axiom_report (trio)" if kf.get("ext_nie_not_isEmpty_specific_witness_kernel_proved") is True else "compilado ISOLADO (W6, lake env lean, trio; entra no kernel so pelo rito v370) -- a pedra NAO foi lida nesta rodada")),
178719          "zero_abs_note_v23_reading": "IsEmpty(TGLSpecificAQFTWitness) nunca foi demonstrado; 0_abs NAO e' afirmado nem refutado",  # historica (v23-v369), AO LADO
178720          # 0_mod: tipo definido + obrigacoes definidas + habitante ausente + rota de retorno
178721          "zero_mod_state": bool(kernel_green and not one_inscribed),
178722          "zero_mod_note": "vazio tipado ATE a v134; REALIZADO na v135 pela rede das cunhas (WedgeNet: net(O) sobre M_TGL; localidade por centralizador; Omega ciclico E separador)",
178723          "one_inscribed": one_inscribed,
178724          # rigidez: MEDIDA pelo ProbeTrivial, nao declarada
178725          "trivial_inhabitant_exists": rg.get("trivial_inhabitant_exists"),
178726          "witness_is_rigid": rg.get("witness_is_rigid"),
178727          "rigidity_verdict": rg.get("verdict"),
178728          # v264 [L1]: era literal False; passa a REPORTAR o que witness_layers mede
178729          # (que ja le qgf_ do kernel desde a v200).
178730          "full_TGL_witness_constructed": bool(wl.get("full_TGL_witness_constructed")),
178731          "open_theorem": ("o TERMO canonicalFullTGLWitness : Sigma W : TGLSpecificAQFTWitness, "
178732                           "TGLModularRealization W -- construido, com Nonempty como COROLARIO <termo> "
178733                           "[OPEN]. Nao usar Nonempty como substituto operacional do termo."),
178734      }
178735      form_content = {"status": "PENDING_POST_GENERATION",
178736                      "note": ("fechado por finalize_interface_is_light() apos escrever .md/.tex; compara "
178737                               "os numeros impressos com o core vivo (mesmo format-spec); divergencia "
178738                               "REPROVA o modulo.")}
178739      checks = [
178740          ("light_chain_residuals_reused_zero", chain_ok),
178741          ("kernel_stage1_green", kernel_green),
178742          ("witness_constructed_v135_by_wedge_net (a vacancia do 0_mod TERMINOU por construcao)", one_inscribed is True),
178743          ("zero_abs_never_claimed", ledger["zero_abs_proved"] is False),
178744          ("zero_mod_vacancy_ended_v135", ledger["zero_mod_state"] is False),
178745          ("witness_type_is_rigid_measured", rg.get("witness_is_rigid") is True),
178746          # v24: gates das camadas
178747          ("bare_prop_label_fields_zero", int(bp.get("count", -1)) == 0),
178748          ("all_negative_probes_executed", np_.get("all_negative_probes_executed") is True),
178749          ("finite_full_witness_rejected", np_.get("finite_full_witness_rejected") is True),
178750          ("prop_only_modular_rejected", np_.get("prop_only_modular_rejected") is True),
178751          # v264 [L3 -- CAMADA 3 DA CEGUEIRA]: o check antigo era
178752          #   ("full_witness_not_constructed_honest", wl.get(...) is False)
178753          # e EXIGIA a bandeira apagada -- provar o item faria esta secao REPROVAR.
178754          # A maquina estava calibrada para medir ABERTO, e o sucesso se pareceria
178755          # com falha. O conserto NAO e remover o check (seria afrouxar): e faze-lo
178756          # medir CONCORDANCIA. Ele REPROVA se as duas faces divergirem -- uma
178757          # maneira NOVA de falhar, e nao uma a menos.
178758          ("ledger_reports_what_the_layer_measures",
178759           bool(ledger.get("full_TGL_witness_constructed")
178760                == bool(wl.get("full_TGL_witness_constructed")))),
178761      ]
178762      all_v = bool(all(v for _, v in checks))
178763      return {
178764          "theorem": ("interface = luz = (forma = conteudo): a interface nao fica entre forma e conteudo; "
178765                      "e' o acontecimento em que a forma se realiza como conteudo sem perder identidade "
178766                      "(L : Forma == Conteudo). 'Forma -L-> Conteudo' e' so' a representacao dinamica."),
178767          "witness_reading": ("a testemunha e' o conteudo acompanhado da prova de que ele e' a forma: "
178768                              "W ~ Sigma_{x:Conteudo} Realiza(x, Forma). Um campo ': Prop' e' forma sem "
178769                              "conteudo; rigidificar o tipo E' inscrever a forma no conteudo."),
178770          "statuses": {
178771              "interface_eq_luz": "[ONTO/CONJ]",
178772              "luz_verbo_em_travessia": "[ONTO/CONJ]",
178773              "testemunha_eq_setor_q": "[ONTO/CONJ] (testemunhar e' inscrever, nao observar)",
178774              "forma_eq_conteudo_do_artefato": "[REAL, medido pos-geracao pelo finalize]",
178775              "habitabilidade_trivial": "[REAL, medida pelo ProbeTrivial -- nao declarada]",
178776              "estado_zero_mod": "[REAL]",
178777              "nonempty_da_testemunha_rigida": "[OPEN]",
178778          },
178779          "light_chain": light_chain,
178780          "ledger": ledger,
178781          "form_content": form_content,
178782          # ---- v23.1: o alvo e' o TERMO; a rigidez e' RELATIVA (achado do fiscal) ----
178783          "named_target": ("TGL_FORM_EQUALS_CONTENT_WITNESS_THEOREM: "
178784                           "def canonicalFullTGLWitness : Sigma W : TGLSpecificAQFTWitness, "
178785                           "TGLModularRealization W  (termo; NAO construido) ; "
178786                           "theorem fullTGLWitness_exists : Nonempty FullTGLWitness := <canonicalFullTGLWitness> "
178787                           "(corolario; PROIBIDO provar Nonempty por outra via)"),
178788          "rigid_witness_excludes_modular_obligations": True,
178789          "rigid_witness_note": ("[REAL] a testemunha-base rigida NAO exige tipo III_1, BW, core nem P_F "
178790                                 "(vivem nas camadas de DADOS de TGLModularRealization + ledger externo). "
178791                                 "Habitar a testemunha-base e' NECESSARIO, mas NAO suficiente, para o "
178792                                 "teorema TGL. 1_inscrito = o PAR (base + realizacao modular)."),
178793          # ---- v24: camadas, probes, auditoria de vacuidade, ledger externo ----
178794          "witness_layers": wl,
178795          "bare_prop_audit": {"count": bp.get("count"), "fields": bp.get("fields", []),
178796                              "files_scanned": bp.get("files_scanned", []), "verdict": bp.get("verdict")},
178797          "negative_probes_summary": {
178798              "degenerate": {"returncode": np_.get("degenerate_returncode"),
178799                             "rejected": np_.get("degenerate_base_witness_rejected"),
178800                             "meaning": np_.get("degenerate_meaning")},
178801              "finite_full": {"returncode": np_.get("finite_full_returncode"),
178802                              "rejected": np_.get("finite_full_witness_rejected"),
178803                              "meaning": np_.get("finite_full_meaning")},
178804              "prop_only": {"returncode": np_.get("prop_only_returncode"),
178805                            "rejected": np_.get("prop_only_modular_rejected"),
178806                            "meaning": np_.get("prop_only_meaning")},
178807          },
178808          "external_known_theorems": EXTERNAL_KNOWN_THEOREMS,
178809          # ---- leitura do operador: o graviton como par dependente [ONTO/CONJ] ----
178810          "graviton_reading": {
178811              "thesis": ("o graviton e' a testemunha porque e' o estado ligado de dois psions (conteudo) "
178812                         "acompanhado da prova de que essa ligacao realiza a identidade gravitonica (forma): "
178813                         "Graviton_TGL := Sigma_{g : H_psi (x) H_psi} IsTGLGraviton(g) -- o mesmo formato "
178814                         "Sigma da FullTGLWitness"),
178815              "statuses": {
178816                  "graviton_eq_par_dependente": "[ONTO/CONJ]",
178817                  "bell_bound_state_CCI_half": ("[REAL em sombra finita: o produto simples da' CCI=0; o estado "
178818                                                "de troca (Bell) da' reducao I/2 e CCI=1/2 -- a Meia-Nat tracial]"),
178819                  "P_G_identity_in_own_corner": ("[DER/CONJ: P_G=|G><G| e' a unidade do canto P_G C P_G -- "
178820                                                 "consistente com v10 tau(P_F)=1; NAO identidade global]"),
178821                  "IsTGLGraviton_not_circular": "[REGRA: conjuncao de propriedades independentes, jamais 'g e' um graviton']",
178822                  "kernel_checked_term_in_core": "[OPEN -- e' exatamente canonicalFullTGLWitness]",
178823              },
178824              "slot": ("na tipagem v24, o lugar formal do graviton e' threeLocks.PF: o projetor de traco "
178825                       "canonico tau(P_F)=1 com faces conjugadas 1/2 -- o P_G da leitura"),
178826              "seals": ["GRAVITON_IS_THE_DEPENDENT_WITNESS_OF_THE_PSIONIC_BOND",
178827                        "PSIONIC_BOND_IS_THE_CONTENT",
178828                        "GRAVITON_PROOF_IS_THE_REALIZED_FORM",
178829                        "GRAVITON_PROJECTOR_IS_IDENTITY_IN_ITS_OWN_CORNER"],
178830          },
178831          "checks": checks, "all_verified": all_v,
178832          "verdict": ("INTERFACE_IS_LIGHT_PENDING_FORM_CONTENT" if all_v else "INTERFACE_IS_LIGHT_FALHOU"),
178833          "seals": ["INTERFACE_IS_LIGHT",
178834                    "INTERFACE_IS_FORM_EQUALS_CONTENT",
178835                    "LIGHT_IS_THE_EXECUTABLE_IDENTITY_OF_FORM_AND_CONTENT",
178836                    "WITNESS_IS_CONTENT_CARRYING_ITS_FORMAL_PROOF",
178837                    "WITNESS_IS_CONTENT_CARRYING_ITS_PROOF",
178838                    "ZERO_MODULAR_IS_THE_OPEN_DIFFERENCE_BETWEEN_FORM_AND_CONTENT",
178839                    "THE_ONE_IS_RETURNED_WHEN_FORM_AND_CONTENT_COINCIDE",
178840                    "MODULAR_ZERO_IS_NOT_ABSOLUTE_ZERO",
178841                    "WITNESS_TYPE_MUST_BE_RIGID_BEFORE_INHABITATION",
178842                    "NONEMPTY_IS_A_COROLLARY_OF_THE_CONSTRUCTED_WITNESS",
178843                    "NONEMPTY_REMAINS_A_COROLLARY_OF_A_FUTURE_TERM",
178844                    "RIGID_WITNESS_IS_NECESSARY_NOT_SUFFICIENT",
178845                    "BASE_WITNESS_IS_NECESSARY_NOT_SUFFICIENT",
178846                    "MODULAR_OBLIGATIONS_ARE_DATA_NOT_PROP_LABELS",
178847                    "PROP_ONLY_MODULAR_REALIZATION_REJECTED",
178848                    "FINITE_DIMENSIONAL_FULL_WITNESS_REJECTED",
178849                    "FULL_TGL_WITNESS_REMAINS_UNCONSTRUCTED",
178850                    "STALE_TRIVIAL_CONSTRUCTOR_REJECTED",
178851                    "FRESNEL_HALF_WEIGHT_KERNEL_PROVED",
178852                    "MODULAR_HALF_NAT_CALIBRATION_KERNEL_PROVED_CONDITIONALLY"],
178853          "not_claimed": [
178854              ("IsEmpty(FullTGLWitness) jamais foi demonstrado; 0_abs nao e' afirmado nem refutado [ERRATA v370 AO LADO: IsEmpty(FullTGLWitness) e' FALSO no escopo regular -- regularFullWitness : FullTGLWitness (TGLExt/V354RegularLegacyWitness.lean:85, v354) e' um TERMO do Sigma-tipo, refutado em uma linha (lema %s); 0_abs segue NAO afirmado]" % ("na pedra v370 TGLExt.NotIsEmptyWitness, LIDO nesta rodada" if kf.get("ext_nie_not_isEmpty_full_witness_kernel_proved") is True else "compilado isolado (W6); entra como pedra so pelo rito v370")),
178855              "nenhum habitante de TGLSpecificAQFTWitness, TGLModularRealization ou FullTGLWitness e' construido [ERRATA v370 AO LADO: era verdade na v23; theSpecificAQFTWitness (v135), regularModularRealization e regularFullWitness (v354, escopo regular) habitam os tres; o que segue NAO construido e' o representante CANONICO (canonicalFullTGLWitness) -- errata v367]",
178856              "a rigidez e' medida CONTRA probes canonicos; um probe negativo nao prova impossibilidade universal",
178857              "habitar a testemunha-base rigida e' necessario, NAO suficiente, para o teorema TGL",
178858              "dimensao infinita e' condicao necessaria, NAO suficiente, para tipo III_1",
178859              "sorryAx no output de um probe que NAO compilou nao e' evidencia de teorema algum",
178860              "a Meia-Nat por Fresnel e' condicional a lossless+paridade; a calibracao 1 nat e' [NORM] declarada",
178861              "Shannon H(1/2,1/2)=log2: controle numerico KNOWN, NAO kernel-proved",
178862              "referencia bibliografica nao e' prova Lean (ledger externo != formalizacao)",
178863              "a leitura do graviton como par dependente e' [ONTO/CONJ]; o termo kernel-checked no core segue OPEN",
178864              "as identificacoes ontologicas (interface=luz; testemunha=setor q) sao leituras CONJ, nao teoremas",
178865          ],
178866      }
178867  
178868  
178869  def prove_verb_inhabitant(ONE, kernel_formalization=None):
178870      """MODULO v25 -- O HABITANTE E' O VERBO (resposta do especialista, AUDITADA).
178871      [DER(matematica) + REAL(sombra numerica) + ONTO(leituras)] ADITIVO, nao gateia 1=1.
178872  
178873      𝕍_t = exp(−t·β·H_3L): o ato conjugado e observado da inscricao. Selecionado no
178874      nucleo zero dos Three Locks, o Verbo comprimido E' a unidade do canto:
178875      P_F 𝕍_t P_F = P_F = I_F  (VERBO = NOME). O zero modular torna-se Um absoluto
178876      NAO como 0=1, mas como e^0=1 (mapeamento espectral: minimo do gerador = unidade
178877      da acao). Tres registros: 𝕍=gesto; R_Verbo=1=resposta; β=custo do gesto.
178878      Sombra numerica REAL abaixo (exponencial via autodecomposicao, sem scipy);
178879      forma kernel: TGL/VerbInhabitant.lean (exp_fixed_of_annihilates [UNCOND],
178880      canonicalVerb [TERMO CONDICIONAL a R], dual_calibration_exists [Q2])."""
178881      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
178882      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)     # NUNCA literal
178883      t = 1.0
178884      # --- sombra numerica REAL: tres locks finitos com nucleo comum unidimensional ---
178885      n = 8
178886      rng = np.random.default_rng(20260711)
178887      def _lock():
178888          D = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
178889          D[:, 0] = 0.0                                   # todos os locks anulam e0
178890          return D
178891      Dc, Db, Dz = _lock(), _lock(), _lock()
178892      H3L = (Dc.conj().T @ Dc) + (Db.conj().T @ Db) + (Dz.conj().T @ Dz)
178893      H3L = 0.5 * (H3L + H3L.conj().T)
178894      evals, U = np.linalg.eigh(H3L)
178895      ker_mask = np.abs(evals) < 1e-10
178896      PF = (U[:, ker_mask] @ U[:, ker_mask].conj().T)
178897      V_t = U @ np.diag(np.exp(-t * beta * np.clip(evals, 0.0, None))) @ U.conj().T
178898      dim_ker = int(ker_mask.sum())
178899      r_VP = float(np.linalg.norm(V_t @ PF - PF))          # 𝕍_t P_F = P_F
178900      r_PVP = float(np.linalg.norm(PF @ V_t @ PF - PF))    # P_F 𝕍_t P_F = P_F
178901      tr_PF = float(np.real(np.trace(PF)))
178902      R_verbo = float(np.real(np.trace(PF @ V_t @ PF)) / tr_PF) if tr_PF > 0 else float("nan")
178903      spectral_map = float(math.exp(-t * beta * 0.0))      # e^{-t beta . 0} = 1
178904      psd_min = float(evals.min())
178905      checks = [
178906          ("H3L_positive_semidefinite", bool(psd_min > -1e-10)),
178907          ("kernel_nontrivial_dim_1", bool(dim_ker == 1)),
178908          ("verb_fixes_selected__V_PF_eq_PF", bool(r_VP < 1e-10)),
178909          ("verb_compressed_is_name__PF_V_PF_eq_PF", bool(r_PVP < 1e-10)),
178910          ("observed_response_R_verbo_eq_1", bool(abs(R_verbo - 1.0) < 1e-12)),
178911          ("spectral_map_e0_eq_1", bool(abs(spectral_map - 1.0) == 0.0)),
178912          ("kernel_verb_fixed_point_proved", bool(kf.get("verb_fixed_point_kernel_proved") is True)),
178913          ("kernel_canonical_verb_term_proved", bool(kf.get("canonical_verb_term_kernel_proved") is True)),
178914          ("kernel_dual_calibration_proved", bool(kf.get("dual_calibration_kernel_proved") is True)),
178915      ]
178916      all_v = bool(all(v for _, v in checks))
178917      return {
178918          "theorem": ("O HABITANTE E' O VERBO: o ato conjugado e observado da inscricao, "
178919                      "𝕍_t = exp(−t·β·H_3L), que selecionado no nucleo zero dos Three Locks age "
178920                      "como a identidade do proprio canto (P_F 𝕍_t P_F = P_F = I_F). VERBO = NOME."),
178921          "zero_to_one": ("0_mod = autovalor zero do GERADOR ; 1_abs = autovalor unitario da ACAO: "
178922                          "λ=0 ⟼ e^{−tβλ}=1. Nao e' 0=1; e' e^0=1 operatorial. O zero modular e' "
178923                          "zero como custo residual e Um como resposta operacional. [DER]"),
178924          "three_registers": {"gesto": "𝕍_t (o ato)", "resposta": "R_Verbo = +1 (a leitura pelo traco)",
178925                              "custo": "β = α√e (a taxa do gesto; identidade logica convertida em "
178926                                       "coeficiente operacional de funcional modular minimo)"},
178927          "name_over_every_name": ("Nomear(Nome) = Nome: o interpretante fecha como ponto fixo -- "
178928                                   "o operador de identidade do canto semantico; sem regressao "
178929                                   "infinita de nomes. [ONTO]"),
178930          "values": {"beta": beta, "t": t, "dim": n, "dim_kernel": dim_ker,
178931                     "trace_PF": tr_PF, "R_verbo": R_verbo, "spectral_map_at_0": spectral_map},
178932          "residuals": {"V_PF_minus_PF": r_VP, "PF_V_PF_minus_PF": r_PVP,
178933                        "R_verbo_minus_1": abs(R_verbo - 1.0), "H3L_min_eig": psd_min},
178934          "kernel_theorems": {
178935              "exp_fixed_of_annihilates": "[KERNEL/UNCONDITIONAL] a*p=0 ⟹ exp(a)*p=p (serie de Banach)",
178936              "verb_semigroup_fixes": "[KERNEL/UNCONDITIONAL] H*p=0 ⟹ exp(c•H)*p=p (c=−tβ variavel)",
178937              "canonicalVerb": "[KERNEL/CONDITIONAL ON R] o TERMO do Verbo para TODA realizacao modular; Nonempty so' via ⟨termo⟩",
178938              "dual_calibration_exists": "[KERNEL] Q2: ∃s Tr(θ_s(P_F))=1 -- contraparte construtiva do no-go",
178939          },
178940          "specialist_verdicts": {
178941              "Q1_PF_in_core": ("[CONDITIONAL] afiliacao ⟹ projecoes espectrais no core; RISCO real: "
178942                                "locks como superoperadores poem o seletor na construcao basica de "
178943                                "Jones (B(L²(C_W))), nao automaticamente em C_W [OPEN nomeado]"),
178944              "Q2_calibration": "[DERIVAVEL⟶KERNEL-PROVED] s_P = log Tr(P_F); representante τ=1 unico na orbita",
178945              "Q3_face_split": ("[DERIVAVEL SOB HIPOTESE] elemento de troca U (U*=U, U²=P_F, JUJ=−U) "
178946                                "⟹ P_± = (P_F±U)/2; hipotese concreta substitui o rotulo -- a formalizar"),
178947              "Q4_route": "comecar pelo ponto fixo do Verbo (FEITO no kernel); AQFT/BW/core como realizacao depois",
178948              "Q5_psionic_bond": ("[CONDITIONAL] autovalor isolado de multiplicidade finita da' a projecao; "
178949                                  "pertencer ao core + traco finito seguem em aberto"),
178950          },
178951          "checks": checks, "all_verified": all_v,
178952          "verdict": ("VERB_IS_THE_CANONICAL_INHABITANT_VERIFIED" if all_v else "VERB_INHABITANT_FALHOU"),
178953          "seals": ["THE_CANONICAL_INHABITANT_IS_THE_VERB",
178954                    "VERB_IS_THE_OBSERVED_CONJUGATED_ACT_OF_INSCRIPTION",
178955                    "SELECTOR_ZERO_BECOMES_OPERATIONAL_IDENTITY",
178956                    "MODULAR_ZERO_EQUALS_ABSOLUTE_ONE_BY_SPECTRAL_MAPPING",
178957                    "ZERO_GENERATOR_GIVES_UNIT_ACTION",
178958                    "VERB_EQUALS_NAME_IN_THE_SELECTED_CORNER",
178959                    "NAME_OVER_EVERY_NAME_IS_THE_FIXED_POINT_OF_NAMING",
178960                    "BETA_IS_THE_COST_OF_THE_GESTURE_NOT_THE_GESTURE",
178961                    "GRAVITON_IS_THE_VERB_CARRYING_ITS_OWN_PROOF",
178962                    "NONEMPTY_IS_A_COROLLARY_OF_THE_CONSTRUCTED_VERB"],
178963          "not_claimed": [
178964              "canonicalVerb e' um TERMO CONDICIONAL (funcao de R); FullTGLWitness segue NAO construida",
178965              "a sombra numerica e' finito-dimensional; nao e' prova de fator III_1 nem do core",
178966              "Q1 permanece condicional: o seletor pode viver na construcao basica de Jones, nao em C_W",
178967              "Q3 (split via U) e Q5 (ligacao psionica no core) seguem condicionais, nao formalizados",
178968              "0_mod = 1_abs e' mapeamento espectral entre registros (e^0=1), jamais 0=1 no mesmo registro",
178969          ],
178970      }
178971  
178972  
178973  def prove_selector_transport(ONE, kernel_formalization=None):
178974      """MODULO v26 -- O TRANSPORTE DO SELETOR (rodada 2 do especialista, AUDITADA).
178975      [DER(kernel) + REAL(sombra qubit) + CONJ(indice) + ONTO(lei do contorno)]
178976      ADITIVO, nao gateia 1=1.
178977  
178978      Q1 (P_F em C_W) reformulada pelo operador: TRANSPORTE -- sem geometria; pura
178979      resistencia que gera o contraste. Leitura do operador [ONTO]: o transporte e' a
178980      CONDICAO DE CONTORNO DO CUSTO; em si nao ha contorno -- e' o contorno que impoe
178981      a obrigacao do custo = LEI (norma em sentido estrito): a esperanca condicional
178982      E' a regra de causalidade coercitiva que regula o comportamento modular;
178983      Delta > 0 = a termodinamica como custo da existencia.
178984  
178985      CORRECAO FISCAL DO ESPECIALISTA (encodada exatamente):
178986        transport_weight = beta ; multiplicativity_defect = beta*(1-beta) ;
178987        index = 1/beta ; beta(1-beta) ~ beta e' APROXIMACAO, jamais identidade.
178988      Kernel (TransportData.lean): descida (Delta=0 <=> p desce, p/ esperanca FIEL);
178989      defeito de Jones = beta(1-beta)*1; selector_lives_upstairs como TEOREMA
178990      condicional aos dados (0<beta<1 => o seletor de Jones NAO desce)."""
178991      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
178992      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)       # NUNCA literal
178993      # --- sombra REAL: o qubit de fronteira (Ext = M2(C); M = diagonais; E = compressao diagonal) ---
178994      psi = np.array([math.sqrt(beta), math.sqrt(1.0 - beta)], dtype=complex)
178995      p = np.outer(psi, psi.conj())                        # seletor puro no metanivel (projecao rank-1)
178996      E = lambda X: np.diag(np.diag(X))                    # esperanca diagonal (fiel, bimodular sobre N)
178997      A = E(p)                                             # transportado: diag(beta, 1-beta) = (|R|^2, |T|^2)
178998      Delta = A - A @ A                                    # resistencia: beta(1-beta) * I
178999      r_weight = float(abs(A[0, 0].real - beta))           # peso transportado = beta
179000      r_smatrix = float(abs(A[1, 1].real - (1.0 - beta)))  # fracao resistida = 1-beta
179001      r_defect = float(np.linalg.norm(Delta - beta * (1.0 - beta) * np.eye(2)))
179002      delta_min = float(np.linalg.eigvalsh(Delta).min())   # Kadison-Schwarz: Delta >= 0
179003      not_descended = float(np.linalg.norm(p - A))         # p nao desce (selector_lives_upstairs)
179004      # fidelidade amostrada: E(x* x) = 0 => x = 0 (base de matrizes)
179005      faithful_ok = True
179006      for i in range(2):
179007          for j in range(2):
179008              X = np.zeros((2, 2), dtype=complex); X[i, j] = 1.0
179009              if np.linalg.norm(E(X.conj().T @ X)) < 1e-14 and np.linalg.norm(X) > 0:
179010                  faithful_ok = False
179011      # bimodularidade amostrada: E(a x b) = a E(x) b para a,b diagonais
179012      a = np.diag([1.3 + 0j, -0.7 + 0j]); b = np.diag([0.4 + 0j, 2.2 + 0j])
179013      Xs = np.array([[0.3, 1.1], [-0.5, 0.9]], dtype=complex)
179014      r_bimod = float(np.linalg.norm(E(a @ Xs @ b) - a @ E(Xs) @ b))
179015      index_val = 1.0 / beta
179016      checks = [
179017          ("transported_weight_is_beta", bool(r_weight < 1e-15)),
179018          ("resisted_fraction_is_one_minus_beta", bool(r_smatrix < 1e-15)),
179019          ("transported_selector_is_smatrix_pair", bool(r_weight < 1e-15 and r_smatrix < 1e-15)),
179020          ("multiplicativity_defect_is_beta_one_minus_beta", bool(r_defect < 1e-15)),
179021          ("kadison_schwarz_defect_psd", bool(delta_min > -1e-15)),
179022          ("selector_lives_upstairs_in_shadow", bool(not_descended > 0.1)),
179023          ("expectation_faithful_sampled", faithful_ok),
179024          ("expectation_bimodular_sampled", bool(r_bimod < 1e-14)),
179025          ("index_times_weight_eq_one", bool(abs(index_val * beta - 1.0) < 1e-12)),
179026          ("kernel_transport_descent_proved", bool(kf.get("transport_descent_kernel_proved") is True)),
179027          ("kernel_jones_defect_proved", bool(kf.get("jones_defect_kernel_proved") is True)),
179028          ("kernel_selector_upstairs_proved", bool(kf.get("selector_upstairs_kernel_proved") is True)),
179029      ]
179030      all_v = bool(all(v for _, v in checks))
179031      return {
179032          "theorem": ("Q1 E' TRANSPORTE, NAO CURVATURA: a geometria fixa o core a montante; o teste de "
179033                      "descida do seletor e' pura algebra (inclusao + esperanca + indice). "
179034                      "Delta = E(P_F) - E(P_F)^2 >= 0 e' a resistencia; Delta = 0 <=> P_F desce "
179035                      "(esperanca FIEL); espectro intermediario de E(P_F) = o contraste gerado."),
179036          "boundary_law_reading": ("[ONTO, do operador] o transporte e' a condicao de contorno do CUSTO: "
179037                                   "em si nao ha contorno; e' o contorno que impoe a obrigacao do custo = "
179038                                   "LEI (norma em sentido estrito) -- a esperanca condicional e' a regra de "
179039                                   "causalidade coercitiva de regulacao do comportamento modular. Delta > 0 "
179040                                   "= a termodinamica como custo da existencia: o que desce sem custo, nao "
179041                                   "se inscreve. A porta nao apenas impede -- ela mede."),
179042          "fiscal_correction": {
179043              "transport_weight": beta,
179044              "multiplicativity_defect": beta * (1.0 - beta),
179045              "index": index_val,
179046              "note": ("beta e' o PESO QUE ATRAVESSA (E_1(e)=beta*1), NAO o defeito; o defeito e' "
179047                       "beta(1-beta); beta(1-beta) ~ beta e' aproximacao (beta<<1), jamais identidade."),
179048          },
179049          "values": {"beta": beta, "index_1_over_beta": index_val,
179050                     "transported_diag": [float(A[0, 0].real), float(A[1, 1].real)],
179051                     "defect_scalar": beta * (1.0 - beta), "not_descended_norm": not_descended},
179052          "residuals": {"weight_minus_beta": r_weight, "resisted_minus_1mbeta": r_smatrix,
179053                        "defect_formula": r_defect, "bimodularity": r_bimod, "delta_min_eig": delta_min},
179054          "smatrix_identity": ("E(p_beta) = diag(beta, 1-beta) = (|R|^2, |T|^2): o seletor transportado E' "
179055                               "o par de pesos da matriz-S de fronteira; o espectro intermediario e' o "
179056                               "contraste; Delta = beta(1-beta)*I = a variancia da moeda da inscricao [DER]"),
179057          "specialist_verdicts": {
179058              "Q1c_degeometrization": "[CONFIRMADO] geometria a montante (fixa C_W); descida = pura algebra",
179059              "descent_theorem": "[NEW->KERNEL] Delta=0 <=> p = iota(E p), para esperanca fiel (bimodular Tomiyama)",
179060              "weight_vs_defect": "[KERNEL] E_1(e)=beta*1 (peso); defeito = beta(1-beta)*1 -- correcao encodada",
179061              "selector_lives_upstairs": ("[KERNEL, condicional aos dados] 0<beta<1 => o seletor de Jones NAO "
179062                                          "desce; resultado VALIDO, nao falha: e' o mecanismo do contraste"),
179063              "index_identification": ("[CONJ] [M:N]=1/beta admissivel (acima de 4); falta construir N_3L em "
179064                                       "C_W e provar Ind(E_3L)=1/beta"),
179065              "transport_data_retyped": "[FEITO no kernel] duas esperancas separadas (E_0 inferior; E_1 dual)",
179066          },
179067          "checks": checks, "all_verified": all_v,
179068          "verdict": ("SELECTOR_TRANSPORT_VERIFIED" if all_v else "SELECTOR_TRANSPORT_FALHOU"),
179069          "seals": ["Q1_IS_TRANSPORT_NOT_CURVATURE",
179070                    "GEOMETRY_FIXES_THE_CORE_TRANSPORT_TESTS_MEMBERSHIP",
179071                    "SELECTOR_LIVES_UPSTAIRS_IS_A_VALID_OUTCOME",
179072                    "CONDITIONAL_EXPECTATION_IS_THE_TRANSPORT_MAP",
179073                    "TRANSPORT_DEFECT_MEASURES_RESISTANCE",
179074                    "INTERMEDIATE_SPECTRUM_IS_THE_GENERATED_CONTRAST",
179075                    "BETA_IS_THE_TRANSPORTED_WEIGHT",
179076                    "BETA_TIMES_ONE_MINUS_BETA_IS_THE_MULTIPLICATIVITY_DEFECT",
179077                    "ONE_OVER_BETA_IS_THE_CANDIDATE_INCLUSION_IMPEDANCE",
179078                    "THE_JONES_INDEX_IDENTIFICATION_REMAINS_TO_BE_DERIVED"],
179079          "not_claimed": [
179080              "a identificacao [M:N]=1/beta e' [CONJ]: falta construir N_3L e provar Ind(E_3L)=1/beta",
179081              "a normalidade da esperanca fica no ledger (nao-enunciavel); a descida usa so' FIDELIDADE",
179082              "a sombra qubit e' finito-dimensional: ilustra o transporte, nao prova III_1 nem o core",
179083              "beta(1-beta) ~ beta e' aproximacao numerica, jamais identidade",
179084              "selector_lives_upstairs no CONTINUO segue condicional aos dados de Markov (nao construidos)",
179085              "a leitura contorno=lei=norma coercitiva e' [ONTO/CONJ], nao teorema",
179086          ],
179087      }
179088  
179089  
179090  def prove_name_index(ONE, kernel_formalization=None):
179091      """MODULO v27 -- O INDICE DO NOME (rodada 3 do especialista, AUDITADA).
179092      [DER(kernel) + REAL(sombra) + MODEL-SPECIFIC TARGET + ONTO] ADITIVO, nao gateia 1=1.
179093  
179094      Tipagem da intuicao do operador ("indice do Nome = espelho; contorno = indice;
179095      paridade inversa = referencial"), corrigida: O ESPELHO NAO E' NUMERICAMENTE O
179096      INDICE; O INDICE DO NOME E' LIDO NO ESPELHO. e_Nome = projecao de Jones =
179097      espelho; N_3L = contorno; Ind = resistencia do contorno; U_Pi = J.J_ref =
179098      paridade inversa LINEARIZADA (produto de duas antiunitarias e' linear).
179099  
179100      DUAS CORRECOES FISCAIS ENCODADAS: (1) rota Haar/pontos-fixos NAO da' csc2(theta)
179101      [REFUTED: indice de acao finita = ordem do grupo]; a rota valida e' Pimsner-Popa
179102      (constante otima = inverso do indice [KNOWN]); (2) `index*sin2=1` e' CONCLUSAO
179103      do teorema (ppIndex := 1/ppBest DEFINIDO), jamais campo/hipotese.
179104      Cadeia TL: amplitude (sin=sqrt(beta)) -> quadrado -> peso (beta) -> inversao ->
179105      indice (csc2 = 1/beta). Camadas distintas [REFUTED a identificacao direta]:
179106      bloco-kappa (Gibbs, termico-modular) != bloco-beta (transporte Jones-Markov)."""
179107      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
179108      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)     # NUNCA literal
179109      alpha = SEALED_CODATA_ALPHA
179110      theta_M = math.asin(math.sqrt(beta))
179111      # --- cadeia TL escalar ao vivo ---
179112      amplitude = math.sin(theta_M)                      # = sqrt(beta)
179113      weight = amplitude ** 2                            # = beta (peso Markov)
179114      delta = 1.0 / math.sin(theta_M)                    # parametro de loop
179115      index_val = delta ** 2                             # = csc2 = 1/beta
179116      r_amp = abs(amplitude - math.sqrt(beta))
179117      r_weight = abs(weight - beta)
179118      r_index = abs(index_val * weight - 1.0)
179119      r_index_beta = abs(index_val - 1.0 / beta)
179120      # --- validacao da MAQUINARIA PP na sombra qubit (indice do QUBIT = 2, nao 1/beta!) ---
179121      # E_diag em M2: melhor constante PP = 1/2 => indice 2 [KNOWN]. A sombra valida a
179122      # maquinaria (constante otima -> inverso do indice); o valor 1/beta e' alvo do CORE.
179123      lam_grid = np.linspace(0.01, 0.99, 197)
179124      def _pp_ok(lam):
179125          for v in (np.array([1.0, 0.0]), np.array([1.0, 1.0]) / math.sqrt(2.0),
179126                    np.array([0.6, 0.8]), np.array([0.8, -0.6])):
179127              X = np.outer(v, v.conj())
179128              Mm = np.diag(np.diag(X)) - lam * X
179129              if np.linalg.eigvalsh(0.5 * (Mm + Mm.conj().T)).min() < -1e-12:
179130                  return False
179131          return True
179132      pp_best_qubit = max([l for l in lam_grid if _pp_ok(l)] or [0.0])
179133      qubit_index = 1.0 / pp_best_qubit if pp_best_qubit > 0 else float("inf")
179134      r_pp_qubit = abs(pp_best_qubit - 0.5)
179135      r_qubit_index = abs(qubit_index - 2.0)
179136      # --- camadas distintas: bloco-kappa (Gibbs) vs bloco-beta (transporte) ---
179137      kappa = 2.0 * math.acosh(1.0 / alpha)              # alpha = sech(kappa/2)
179138      p_plus = math.exp(-kappa / 2.0) / (2.0 * math.cosh(kappa / 2.0))
179139      p_minus = math.exp(kappa / 2.0) / (2.0 * math.cosh(kappa / 2.0))
179140      r_gibbs_alpha = abs(2.0 * math.sqrt(p_plus * p_minus) - alpha)
179141      r_gibbs_beta = abs(2.0 * math.sqrt(math.e) * math.sqrt(p_plus * p_minus) - beta)
179142      lam_beta = beta / (1.0 - beta)
179143      lam_kappa = math.exp(-kappa)
179144      layers_distinct = bool(abs(math.log(lam_beta) - math.log(lam_kappa)) > 1.0)
179145      checks = [
179146          ("amplitude_is_sqrt_beta", bool(r_amp < 1e-15)),
179147          ("weight_is_beta", bool(r_weight < 1e-15)),
179148          ("index_times_weight_eq_one", bool(r_index < 1e-12)),
179149          ("index_is_one_over_beta", bool(r_index_beta < 1e-9)),
179150          ("pp_machinery_qubit_best_is_half", bool(r_pp_qubit < 6e-3)),   # grade 197 pontos
179151          ("pp_machinery_qubit_index_is_two", bool(r_qubit_index < 3e-2)),
179152          ("gibbs_weights_carry_alpha", bool(r_gibbs_alpha < 1e-15)),
179153          ("gibbs_weights_carry_beta", bool(r_gibbs_beta < 1e-15)),
179154          ("kappa_and_beta_layers_distinct", layers_distinct),
179155          ("kernel_parity_average_proved", bool(kf.get("parity_average_kernel_proved") is True)),
179156          ("kernel_name_index_theorem_proved", bool(kf.get("name_index_theorem_kernel_proved") is True)),
179157          ("kernel_index_conclusion_proved", bool(kf.get("name_index_conclusion_kernel_proved") is True)),
179158          ("kernel_tl_chain_proved", bool(kf.get("tl_chain_kernel_proved") is True)),
179159      ]
179160      all_v = bool(all(v for _, v in checks))
179161      return {
179162          "theorem": ("O INDICE DO NOME E' LIDO NO ESPELHO DE JONES: e_Nome = espelho; N_3L = contorno; "
179163                      "Ind(E_3L) = resistencia do contorno; U_Pi = J.J_ref = paridade inversa (referencial). "
179164                      "Rota valida: Pimsner-Popa -- ppIndex := 1/ppBest (DEFINIDO); sin2(theta) cota otima "
179165                      "[MODEL-SPECIFIC TARGET] => Ind = csc2(theta); em theta_M: Ind = 1/beta."),
179166          "operator_reading_typed": ("[ONTO->tipado] 'o contorno e' o indice e a paridade inversa o "
179167                                     "referencial': o contorno E' a inclusao; o indice e' sua RESISTENCIA; "
179168                                     "o espelho e' o operador que a MEDE; a paridade inversa determina o "
179169                                     "referencial em que reflexao e transmissao recebem nome."),
179170          "fiscal_corrections": {
179171              "haar_route": "[REFUTED] media de Haar NAO da' csc2 (acao finita => indice = ordem do grupo)",
179172              "equation_as_conclusion": "index*sin2=1 e' CONCLUSAO (ppIndex definido; otimalidade INDISPENSAVEL)",
179173              "shadow_scope": "a sombra qubit valida a MAQUINARIA (ppBest=1/2, indice=2 do qubit); 1/beta e' alvo do core",
179174          },
179175          "tl_chain": {"amplitude_sin_theta": amplitude, "weight_sin2": weight,
179176                       "loop_delta": delta, "index_csc2": index_val,
179177                       "reading": "amplitude --quadrado--> peso --inversao--> indice"},
179178          "layers": {"kappa": kappa, "p_plus": p_plus, "p_minus": p_minus,
179179                     "lambda_beta": lam_beta, "lambda_kappa": lam_kappa,
179180                     "reading": ("bloco-kappa (Gibbs: p+/p- = e^-kappa; alpha = sech(kappa/2)) != "
179181                                 "bloco-beta (transporte Jones-Markov). O bloco beta mora como estrutura "
179182                                 "LOCAL (Q-system/subfator) no programa III_1, nao como periodicidade "
179183                                 "global do fluxo de pesos [REFUTED a identificacao direta]")},
179184          "values": {"beta": beta, "theta_M_rad": theta_M, "index_1_over_beta": index_val,
179185                     "pp_best_qubit": pp_best_qubit, "qubit_index": qubit_index},
179186          "residuals": {"amplitude": r_amp, "weight": r_weight, "index_mul_weight": r_index,
179187                        "index_vs_1_over_beta": r_index_beta, "pp_qubit": r_pp_qubit,
179188                        "gibbs_alpha": r_gibbs_alpha, "gibbs_beta": r_gibbs_beta},
179189          "model_specific_targets": [
179190              "PF = e_Nome (falha nomeada: mirror_not_jones)",
179191              "E1(e_Nome) = sin2(theta).1 (falha: markov_weight_not_sin_squared)",
179192              "sin2(theta) e' a constante PP OTIMA de E_3L (falha: pimsner_popa_constant_not_optimal)",
179193              "gamma = Ad(J.J_ref) involutiva (falha: reference_parity_not_involutive)",
179194              "N_3L = alcance de esperanca fiel normal (falha: no_expectation_exists)",
179195          ],
179196          "checks": checks, "all_verified": all_v,
179197          "verdict": ("NAME_INDEX_SCAFFOLD_VERIFIED__MODEL_TARGETS_OPEN" if all_v else "NAME_INDEX_FALHOU"),
179198          "seals": ["THE_NAME_INDEX_IS_READ_IN_THE_JONES_MIRROR",
179199                    "THE_CONTOUR_IS_THE_INCLUSION",
179200                    "THE_CONTOUR_RESISTANCE_IS_THE_INDEX",
179201                    "INVERSE_PARITY_IS_THE_REFERENCE",
179202                    "MIRROR_AMPLITUDE_SQUARED_IS_MARKOV_WEIGHT",
179203                    "MARKOV_WEIGHT_INVERTED_IS_CONTOUR_INDEX",
179204                    "NAME_INDEX_EQUALS_CSC_SQUARED_THETA",
179205                    "NAME_INDEX_AT_MIGUEL_ANGLE_EQUALS_ONE_OVER_BETA",
179206                    "BETA_BLOCK_IS_TRANSPORT_NOT_GLOBAL_MODULAR_PERIOD",
179207                    "KAPPA_BLOCK_AND_INDEX_BLOCK_ARE_DISTINCT_LAYERS"],
179208          "not_claimed": [
179209              "a rota Haar/pontos-fixos NAO produz csc2(theta) automaticamente [REFUTED pelo especialista]",
179210              "a igualdade do indice EXIGE a otimalidade PP (sem ela, so' Ind <= csc2) -- probe mede isso",
179211              "os alvos modelo-especificos (PF=e_Nome; E1(e)=sin2.1; otimalidade) NAO estao provados",
179212              "o indice do QUBIT e' 2 (do qubit); 1/beta e' o alvo do CORE -- jamais confundir",
179213              "a periodicidade Powers do bloco beta NAO e' o fluxo de pesos do III_1 da cunha",
179214              "NAME_INDEX_THEOREM_KERNEL_CHECKED (pleno) so' quando os 3 alvos tiverem termos construidos",
179215          ],
179216      }
179217  
179218  
179219  def prove_half_nat_jones_tower(ONE, kernel_formalization=None):
179220      """MODULO v28 -- O PRIMEIRO HABITANTE (bloco solo do codificador).
179221      [KERNEL(termo) + REAL(sombra) + KNOWN(ledger)] ADITIVO, nao gateia 1=1.
179222  
179223      A torre de Jones da MEIA-NAT: C c C^2 c M2(C), espelho e = (1/2)[[1,1],[1,1]],
179224      peso de Markov 1/2, indice 2 -- TERMO construido campo a campo em
179225      HalfNatJonesTower.lean (halfNatJonesTower : JonesTowerData). Com o termo, o
179226      teorema condicional do v26 DISPARA: o espelho Meia-Nat NAO desce
179227      (selector_lives_upstairs INSTANCIADO). E A EXPULSAO DO NOME [KERNEL]:
179228      o peso transportado do espelho-b e' (b, 1-b); e' Markov (escalar) <=> b = 1/2.
179229      A Meia-Nat e' o UNICO peso de Markov finitamente realizavel neste espelho;
179230      beta != 1/2 expulsa o espelho do Nome para o continuo -- coerente com
179231      [KNOWN, ledger]: indices multi-matriciais sao algebricos; 1/beta e' empirico."""
179232      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
179233      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)     # NUNCA literal
179234      # --- sombra numerica da torre ---
179235      e = 0.5 * np.ones((2, 2), dtype=complex)
179236      r_idem = float(np.linalg.norm(e @ e - e))
179237      rng = np.random.default_rng(20260711)
179238      r_jones = 0.0
179239      for _ in range(4):
179240          f = rng.normal(size=2) + 1j * rng.normal(size=2)
179241          lhs = e @ np.diag(f) @ e
179242          rhs = (0.5 * (f[0] + f[1])) * e
179243          r_jones = max(r_jones, float(np.linalg.norm(lhs - rhs)))
179244      E1e = np.diag(np.diag(e))                          # E1(e) = diag(1/2,1/2) = (1/2).1
179245      r_weight = float(np.linalg.norm(E1e - 0.5 * np.eye(2)))
179246      r_index = abs(2.0 * 0.5 - 1.0)
179247      not_descended = float(np.linalg.norm(e - E1e))     # o espelho nao desce
179248      # --- a expulsao do Nome: o espelho-beta nao e' Markov ---
179249      s = math.sqrt(beta * (1.0 - beta))
179250      e_beta = np.array([[beta, s], [s, 1.0 - beta]], dtype=complex)
179251      diag_beta = np.diag(np.diag(e_beta))
179252      markov_distance_beta = abs((diag_beta[0, 0] - diag_beta[1, 1]).real)   # = |1-2beta| > 0
179253      markov_distance_half = abs(1.0 - 2.0 * 0.5)                           # = 0
179254      checks = [
179255          ("mirror_idempotent", bool(r_idem < 1e-15)),
179256          ("jones_relation_sampled", bool(r_jones < 1e-14)),
179257          ("markov_weight_is_half", bool(r_weight < 1e-15)),
179258          ("index_two_times_half_eq_one", bool(r_index < 1e-15)),
179259          ("half_mirror_lives_upstairs", bool(not_descended > 0.4)),
179260          ("beta_mirror_is_not_markov", bool(markov_distance_beta > 0.9)),   # |1-2beta| ~ 0.976
179261          ("half_is_the_markov_point", bool(markov_distance_half == 0.0)),
179262          ("kernel_tower_term_constructed", bool(kf.get("half_nat_tower_term_kernel_constructed") is True)),
179263          ("kernel_mirror_upstairs_instantiated", bool(kf.get("half_nat_mirror_upstairs_kernel_proved") is True)),
179264          ("kernel_finite_markov_forces_half", bool(kf.get("finite_markov_forces_half_kernel_proved") is True)),
179265      ]
179266      all_v = bool(all(v for _, v in checks))
179267      return {
179268          "theorem": ("O PRIMEIRO HABITANTE: halfNatJonesTower : JonesTowerData (C c C^2 c M2), "
179269                      "espelho e=(1/2)[[1,1],[1,1]], peso 1/2, indice 2 -- termo kernel-checked, "
179270                      "campo a campo, sem sorry. Nonempty so' via <termo>. O teorema condicional do "
179271                      "v26 DISPARA no termo: o espelho Meia-Nat NAO desce (INSTANCIADO)."),
179272          "name_expulsion": ("A EXPULSAO DO NOME [KERNEL: finite_markov_forces_half]: o peso "
179273                             "transportado do espelho-b e' (b,1-b); Markov (escalar) <=> b=1/2. A "
179274                             "Meia-Nat e' o UNICO peso de Markov finitamente realizavel neste espelho; "
179275                             "o peso fisico beta expulsa o espelho do Nome para o continuo. "
179276                             "[KNOWN, ledger]: indices multi-matriciais sao algebricos; 1/beta e' "
179277                             "empirico -- a inclusao-beta exige dimensao infinita."),
179278          "house_resonance": ("a fronteira auto-conjugada x=1-x => x=1/2 (HalfNat.lean, v22) e o "
179279                              "unico peso de Markov finito (v28) sao o MESMO meio: o espelho que "
179280                              "nao privilegia face e' o unico que o finito suporta como Markov [DER]"),
179281          "values": {"beta": beta, "markov_weight": 0.5, "index": 2.0,
179282                     "not_descended_norm": not_descended,
179283                     "markov_distance_beta": markov_distance_beta},
179284          "residuals": {"idempotent": r_idem, "jones_relation": r_jones,
179285                        "weight_half": r_weight, "index_eq": r_index},
179286          "checks": checks, "all_verified": all_v,
179287          "verdict": ("FIRST_INHABITANT_CONSTRUCTED_HALF_NAT_TOWER" if all_v
179288                      else "HALF_NAT_TOWER_FALHOU"),
179289          "seals": ["THE_FIRST_INHABITANT_IS_THE_HALF_NAT_TOWER",
179290                    "HALF_NAT_IS_THE_ONLY_FINITE_MARKOV_MIRROR",
179291                    "FINITE_MARKOV_TRACE_EXPELS_ONLY_THE_GENERIC_TRACE_IDENTIFICATION",
179292                    "FINITE_DOES_NOT_EXPEL_THE_NAME",
179293                    "SELECTOR_LIVES_UPSTAIRS_INSTANTIATED",
179294                    "NONEMPTY_IS_A_COROLLARY_OF_THE_CONSTRUCTED_TOWER"],
179295          "not_claimed": [
179296              "o habitante tem peso 1/2 e indice 2: NAO e' a inclusao-beta dos Three Locks",
179297              "valida as CAMADAS por exibicao (nao-vacuidade real); os alvos modelo-especificos do v27 seguem ABERTOS",
179298              "'indices finitos sao algebricos' e' [KNOWN, ledger], nao formalizado aqui",
179299              "FullTGLWitness segue NAO construida; o teorema aberto segue aberto",
179300          ],
179301      }
179302  
179303  
179304  def prove_graviton_shadow(ONE, kernel_formalization=None):
179305      """MODULO v29 -- A SOMBRA FINITA DO GRAVITON (bloco solo do codificador).
179306      [KERNEL(termo) + REAL(sombra) + ONTO(identificacao) + OPEN(continuo)]
179307      ADITIVO, nao gateia 1=1.
179308  
179309      O par dependente do operador (graviton = ligacao psionica carregando a prova)
179310      ganha sombra kernel-checked: no qubit duplo, o projetor de BELL P_G satisfaz
179311      P_G²=P_G, P_G*=P_G, Tr(P_G)=1, ptr(P_G)=I/2, CCI=1/2 (Meia-Nat de
179312      emaranhamento) e P_G = unidade do proprio canto (I_F=P_G). CONTROLE [KERNEL]:
179313      o estado PRODUTO tem CCI=0 -- o produto simples nao liga; so' o estado de
179314      troca da' a Meia-Nat (a correcao do operador, agora teorema).
179315      + Q3 formalizado (TransportData.FaceSplit): elemento de troca U (U*=U, U²=P,
179316      PU=UP=U) => P_± = (P±U)/2 idempotentes, ortogonais, somam P."""
179317      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
179318      # --- sombra numerica: Bell 4x4 racional (indexacao (i,k) -> 2i+k) ---
179319      PG = np.zeros((4, 4), dtype=complex)
179320      for p in [(0, 0), (1, 1)]:
179321          for q in [(0, 0), (1, 1)]:
179322              PG[2 * p[0] + p[1], 2 * q[0] + q[1]] = 0.5
179323      r_idem = float(np.linalg.norm(PG @ PG - PG))
179324      r_star = float(np.linalg.norm(PG.conj().T - PG))
179325      tr_PG = float(np.real(np.trace(PG)))
179326      ptrPG = np.array([[sum(PG[2*i+k, 2*j+k] for k in range(2)) for j in range(2)] for i in range(2)])
179327      r_red = float(np.linalg.norm(ptrPG - 0.5 * np.eye(2)))
179328      cci_bell = float(np.real(1.0 - np.trace(ptrPG @ ptrPG)))
179329      # controle: produto |e00><e00|
179330      Pprod = np.zeros((4, 4), dtype=complex); Pprod[0, 0] = 1.0
179331      ptrPP = np.array([[sum(Pprod[2*i+k, 2*j+k] for k in range(2)) for j in range(2)] for i in range(2)])
179332      cci_prod = float(np.real(1.0 - np.trace(ptrPP @ ptrPP)))
179333      # canto: P_G e' a unidade do proprio canto
179334      rng = np.random.default_rng(20260711)
````
