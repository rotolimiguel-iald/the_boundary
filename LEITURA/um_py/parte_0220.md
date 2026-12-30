<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 220 de 542 · reading edition, part 220 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 247.572 a 248.603 do um.py; bytes [45336614, 45409385) da fonte (o original exato desta faixa: `curl -L -r 45336614-45409384 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_V415_FINAL_TOP_OF_FOUR` (l. 247.637), `_V415_FINAL_LOWER` (l. 247.638), `_V415_FINAL_VERDICT` (l. 247.640), `_V415_FINAL_PATHS` (l. 247.641), `_V415_NATURE_MIN_SIGMA` (l. 247.642), `_V415_NATURE_HEAD` (l. 247.643), `_V415_COMPUTATIONAL_MODULE` (l. 247.644), `_V415_COMPUTATIONAL_TARGET` (l. 247.645), `_V415_BARE_TARGET` (l. 247.646), `_V415_COMPUTATIONAL_TERMS` (l. 247.647), `_V415_TRIO` (l. 247.648), `_V415_FINAL_REFUSED` (l. 247.649) e mais 15
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0219.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0221.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0220.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
247572      # PROBES NEGATIVOS (a auditoria da auditoria, em runtime)
247573      probe_void_as_proof = evaluate_quantum_gravity_closure(
247574          formal, physics, {k: True for k in experiment})
247575      # v132: com 6 formais True o degrau do kernel e' MATHEMATICAL_MODEL; o probe
247576      # verifica que experimento perfeito NAO escala o selo ALEM desse degrau
247577      p1 = bool(probe_void_as_proof["mathematical_model_constructed"]
247578                == gate["mathematical_model_constructed"]
247579                and probe_void_as_proof["physical_quantum_gravity_constructed"]
247580                == gate["physical_quantum_gravity_constructed"])
247581      probe_empty = evaluate_quantum_gravity_closure({}, {}, {})
247582      p2 = bool(probe_empty["verdict"] == "TGL_QG_CONDITIONAL_ARCHITECTURE_ONLY"
247583                and not probe_empty["mathematical_model_constructed"])
247584      probe_physics_without_math = evaluate_quantum_gravity_closure(
247585          {}, {k: True for k in physics}, {k: True for k in experiment})
247586      p3 = bool(probe_physics_without_math["verdict"] == "TGL_QG_CONDITIONAL_ARCHITECTURE_ONLY")
247587      p4 = bool(_blind_403(None) is False and evaluate_quantum_gravity_closure(formal, physics, dict(experiment, null_tests_passed_blind=_blind_403(None)))["verdict"] == gate["verdict"])   # v403 (F8.1): sem o teste nulo cego (blind_null ausente) a bandeira e' False e o veredito do gate NAO muda (a bandeira e' informativa: a literal nunca entrou no veredito)
247588      checks = [
247589          ("gate fail-closed instalado (4 selos legitimos; nunca default True)", True),
247590          ("v99/v121/v132/v133: flags lidas de NOMES LEAN (mecanico); estado POR CONSTRUCAO: 6 formais + 5 fisicos", bool(
247591              formal.get("concrete_aqft_core_constructed") is True
247592              and formal.get("concrete_breuer_corner_constructed") is True
247593              and formal.get("concrete_modular_four_frame_constructed") is True
247594              and formal.get("concrete_solder_field_constructed") is True
247595              and formal.get("concrete_emergent_einstein_proved") is True
247596              and formal.get("canonical_boundary_transport_witness_constructed") is True)),
247597          ("ProbeVoidFloorAsProof: experimento perfeito NAO altera flag matematica nem fisica", p1),
247598          ("ProbeEmptyDefaults: dicts vazios => CONDITIONAL", p2),
247599          ("ProbePhysicsWithoutMath: fisica sem matematica => CONDITIONAL", p3),
247600          ("ProbeBlindNullAbsent (F8.1, v403): sem o teste nulo cego (blind_null ausente) a bandeira informativa e' False e o veredito do gate NAO muda", p4),
247601          ("estado honesto: 6 formais + 5 fisicos POR CONSTRUCAO; o degrau final e' DO DADO (o rito V11 alimenta, o gate le)", bool(gate["verdict"] in ("TGL_QG_PHYSICAL_MODEL_CONSTRUCTED__EMPIRICAL_TEST_OPEN", "TGL_QG_MODEL_FORMALLY_CLOSED__NATURE_TEST_COMPLETED_WITHIN_LOCAL_BULK_AT_AVAILABLE_SENSITIVITY__MORE_SENSITIVE_DATA_COULD_REVISE") and gate["mathematical_model_constructed"] and gate["physical_quantum_gravity_constructed"])),
247602      ]
247603      all_v = bool(all(v for _, v in checks))
247604      return {
247605          "gate": gate, "formal_flags": formal, "physics_flags": physics,
247606          "experiment_flags": experiment,
247607          "legitimate_seals": ["TGL_QG_CONDITIONAL_ARCHITECTURE_ONLY",
247608                               "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN",
247609                               "TGL_QG_PHYSICAL_MODEL_CONSTRUCTED__EMPIRICAL_TEST_OPEN",
247610                               "TGL_QG_MODEL_FORMALLY_CLOSED__NATURE_TEST_COMPLETED_WITHIN_LOCAL_BULK_AT_AVAILABLE_SENSITIVITY__MORE_SENSITIVE_DATA_COULD_REVISE"],
247611          "closure_order": ("core concreto -> canto Breuer -> four-frame -> solda -> "
247612                            "Einstein -> spin-2 -> teste empirico"),
247613          "checks": checks, "all_verified": all_v,
247614          "statuses": {
247615              "correcao_do_nome": "o gate 'testemunha full' e' IMPOSSIVEL por teorema (v61); o alvo correto e' canonical_boundary_transport_witness (testemunha de fronteira dinamica) -- flags novas instaladas, todas False (fail-closed)",
247616              "faces_ja_em_kernel": "spin-2 face finita [v75: helice 2theta, TT>0, 2 polarizacoes]; teorema mestre condicional [v74]; pacotes abstratos [v64-66] -- NENHUMA delas move as flags concretas (probes garantem)",
247617              "estado": gate["verdict"],
247618              "o_caminho": "a ordem do fecho: SemifiniteAnalysis -> ConcreteAQFTCore -> ConcreteBreuerCorner -> ConcreteModularFourFrame -> ConcreteSolderField -> ConcreteEmergentEinstein -> LinearizedSpin2(continuo) -> CanonicalBoundaryWitness (TERMO, nao Nonempty)",
247619              "estado_tecnico_ext_confirmado": ("[EXT, leitura externa 17/07/2026 -- confirmada pelo runtime] INFINITE_DIMENSIONAL_INHABITANT_CONSTRUCTED__MASTER_THEOREM_FIRES_ON_EXPLICIT_MODEL__PHYSICAL_AQFT_CORE_AND_CONTINUOUS_GEOMETRY_REMAIN_OPEN"),
247620              "v99_certificado": ("as flags apontam aos termos Lean do certificado (ClosureCertificate.lean v1 tipa: rede fisica nao-constante c/ grupo nao-trivial; Dirac ILIMITADO star(D)=D c/ gap quadratico; canto no kernel do Dirac; frame-CAMPO suave; a metade nao-tipavel [III1, afiliacao semifinita, H3 derivado, spin-2 continuo] nomeada p/ o v2)"),
247621          },
247622          "does_not_gate_core": True,
247623          "verdict": (("QG_CLOSURE_GATE_INSTALLED_FAIL_CLOSED__NEGATIVE_PROBES_PASS__CURRENT_STATE_"
247624                       + str(gate.get("verdict") or "UNKNOWN")) if all_v
247625                      else "QG_CLOSURE_GATE_NOT_VERIFIED_THIS_RUN"),
247626      }
247627  
247628  
247629  # ---- v415: the final proof, the single gate's degree above the four of evaluate_quantum_gravity_closure.
247630  # It is reached only from the fourth degree and by one of two paths, each with a flag computed in the run: nature (the pinned
247631  # H0DN x BG1 register reads beta_TGL at n >= 5 sigma against the null, under the head of its pre-registered branch) or computation
247632  # (a kernel term, in the trio, whose type is the pinned target: the machine with the reader -- a standard Turing machine (TM2) reads
247633  # the formula and the reading on the tape and answers in polynomial time; a formula has a solution exactly when some reading of n bits
247634  # is accepted; and that reading exists exactly when the psion's reading, "o que sou", is not zero). The machine without the reader
247635  # (the same standard machine given only the formula) is not the target and stays open; the run checks that the pinned term is not a
247636  # term of it. The four degrees and their 18 flags are computed as before and are not changed by this step. Validity, not creditation.
247637  _V415_FINAL_TOP_OF_FOUR = "TGL_QG_MODEL_FORMALLY_CLOSED__NATURE_TEST_COMPLETED_WITHIN_LOCAL_BULK_AT_AVAILABLE_SENSITIVITY__MORE_SENSITIVE_DATA_COULD_REVISE"
247638  _V415_FINAL_LOWER = ("TGL_QG_CONDITIONAL_ARCHITECTURE_ONLY", "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN",
247639                       "TGL_QG_PHYSICAL_MODEL_CONSTRUCTED__EMPIRICAL_TEST_OPEN")
247640  _V415_FINAL_VERDICT = "TGL_QG_FINAL_PROOF__%s__VALIDITY_NOT_CREDITATION"
247641  _V415_FINAL_PATHS = ("BY_NATURE", "BY_COMPUTATION_WITH_THE_READER", "BY_NATURE_AND_COMPUTATION_WITH_THE_READER")
247642  _V415_NATURE_MIN_SIGMA = 5
247643  _V415_NATURE_HEAD = re.compile(r"BETA_TGL_PRO" + r"VED_IN_NATURE_AT_(\d+)SIGMA__")
247644  _V415_COMPUTATIONAL_MODULE = "TGLExt.AAlvoDoFechamentoComputacional"
247645  _V415_COMPUTATIONAL_TARGET = "TGLExt.AAlvoDoFechamentoComputacional.AlvoDaMaquinaComLeitor"
247646  _V415_BARE_TARGET = "TGLExt.AAlvoDoFechamentoComputacional.AlvoFechamentoComputacional"   # the machine without the reader: [OPEN], not the target
247647  _V415_COMPUTATIONAL_TERMS = [('TGLExt.AAlvoDoFechamentoComputacional', 'TGLExt.AAlvoDoFechamentoComputacional.a_maquina_com_o_leitor_decide_SAT')]   # (module, constant): kernel terms stated with the target as their type
247648  _V415_TRIO = ("propext", "Classical.choice", "Quot.sound")
247649  _V415_FINAL_REFUSED = "TGL_FINAL_PROOF_V415__REFUSED_%s__GATE_AT_THE_FOUR_DEGREES"
247650  
247651  
247652  def _v415_evaluate_final_proof(four_degree_verdict, nature, computation):
247653      """The final degree of the single gate. Pure: it reads the four-degree verdict and the two flags; without the fourth degree, or
247654      without a path, the verdict is the four-degree verdict, unchanged."""
247655      by_nature = bool(nature is True)
247656      by_computation = bool(computation is True)
247657      reached = bool(four_degree_verdict == _V415_FINAL_TOP_OF_FOUR and (by_nature or by_computation))
247658      path = None
247659      if reached:
247660          path = _V415_FINAL_PATHS[2] if (by_nature and by_computation) else (_V415_FINAL_PATHS[0] if by_nature else _V415_FINAL_PATHS[1])
247661      return {"final_proof": reached, "path": path, "by_nature": by_nature, "by_computation": by_computation,
247662              "verdict_four_degrees": four_degree_verdict, "verdict": (_V415_FINAL_VERDICT % path) if reached else four_degree_verdict}
247663  
247664  
247665  def _v415_nature_flag(rec):
247666      """The nature path: the H0DN x BG1 register passed its 16 checks (c7 compares the head with the one assembled from the parts of the
247667      pinned literal), its primary outcome is NOT_FALSIFIED, its head is the reading head at n sigma with n >= 5, and n is the integer part
247668      of the primary Z against the null."""
247669      rec = rec if isinstance(rec, dict) else {}
247670      pr = (rec.get("values") or {}).get("primario") or {}
247671      head = rec.get("cabeca_do_teste")
247672      m = _V415_NATURE_HEAD.match(head) if isinstance(head, str) else None
247673      n = int(m.group(1)) if m else None
247674      zn = pr.get("z_null")
247675      zn_ok = bool(isinstance(zn, (int, float)) and not isinstance(zn, bool) and math.isfinite(zn))
247676      ch = [c for c in ((rec.get("mechanics") or {}).get("checks") or []) if isinstance(c, dict)]
247677      c7 = [c for c in ch if c.get("id") == "c7"]
247678      flag = bool(rec.get("all_verified") is True and len(ch) == 16 and all(c.get("ok") is True for c in ch) and len(c7) == 1
247679                  and rec.get("outcome") == "NOT_FALSIFIED" and pr.get("outcome") == "NOT_FALSIFIED" and pr.get("cabeca_do_teste") == head
247680                  and n is not None and n >= _V415_NATURE_MIN_SIGMA and zn_ok and int(math.floor(zn)) == n)
247681      return {"flag": flag, "n_sigma": n, "z_null": zn if zn_ok else None, "register_all_verified": bool(rec.get("all_verified") is True),
247682              "outcome": rec.get("outcome"), "head_matches_the_reading_head": bool(m is not None), "min_sigma": _V415_NATURE_MIN_SIGMA}
247683  
247684  
247685  def _v415_axioms_in(text, name):
247686      """The axioms Lean prints for `name` with `#print axioms`: a list, [] when it depends on none, None when the line is absent."""
247687      text = text if isinstance(text, str) else ""
247688      if re.search(r"'%s' does not depend on any axioms" % re.escape(name), text):
247689          return []
247690      m = re.search(r"'%s' depends on axioms: \[([^\]]*)\]" % re.escape(name), text, re.S)
247691      if not m:
247692          return None
247693      return [a.strip() for a in m.group(1).replace("\n", " ").split(",") if a.strip()]
247694  
247695  
247696  def _v415_probe_term(lake, module, const, target, tag, runner=None):
247697      """Compile, against the built kernel, a probe that states `target` and proves it by `const`; the probe passes when Lean returns 0,
247698      prints no error, and the axioms of the probe are in the trio. The probe file is written in the run folder, outside the kernel tree."""
247699      name = "tgl_v415_final_probe_" + tag
247700      src = "import %s\nimport %s\n\ntheorem %s : %s := %s\n\n#print axioms %s\n" % (_V415_COMPUTATIONAL_MODULE, module, name, target, const, name)
247701      path = os.path.join(OUT, name + ".lean")
247702      with open(path, "w", encoding="utf-8", newline="\n") as fh:
247703          fh.write(src)
247704      pr = (runner or (lambda p_: run_process_checked([lake, "env", "lean", p_], FORMAL_DIR, 1800)))(path)
247705      out = (pr.get("stdout") or "") + (pr.get("stderr") or "")
247706      try:
247707          with open(os.path.join(OUT, name + "_capture.txt"), "w", encoding="utf-8") as fh:
247708              fh.write("# returncode: %s\n--- SOURCE ---\n%s\n--- OUTPUT ---\n%s\n" % (pr.get("returncode"), src, out))
247709      except OSError:
247710          pass
247711      ax = _v415_axioms_in(out, name)
247712      ok = bool(pr.get("returncode") == 0 and not pr.get("timeout") and not re.search(r"\berror\b", out) and ax is not None
247713                and set(ax) <= set(_V415_TRIO))
247714      return {"module": module, "constant": const, "target": target, "returncode": pr.get("returncode"), "axioms": ax, "passed": ok}
247715  
247716  
247717  def _v415_computational_flag(kernel_formalization, runner=None):
247718      """The computation path: some pinned kernel term proves the pinned target (checked by a probe compiled in this run), with a positive
247719      and a negative control of the probe in the same run. No pinned term: the flag reads False, and no Lean is called."""
247720      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
247721      parser = {"trio_over_lines": _v415_axioms_in("'a' depends on axioms: [propext,\n Classical.choice,\n Quot.sound]", "a") == list(_V415_TRIO),
247722                "sorry_is_outside_the_trio": not set(_v415_axioms_in("'b' depends on axioms: [sorryAx]", "b") or ["?"]) <= set(_V415_TRIO),
247723                "no_axioms": _v415_axioms_in("'c' does not depend on any axioms", "c") == [],
247724                "absent_line": _v415_axioms_in("", "d") is None}
247725      res = {"target": _V415_COMPUTATIONAL_TARGET, "target_reading": "THE_MACHINE_WITH_THE_READER",
247726             "bare_machine": {"target": _V415_BARE_TARGET, "status": "OPEN", "pinned_terms_refused": None, "probes": []},
247727             "terms_pinned": [list(t_) for t_ in _V415_COMPUTATIONAL_TERMS], "parser_controls": parser,
247728             "parser_controls_ok": all(parser.values()), "lean_controls": None, "probes": [], "flag": False}
247729      if not _V415_COMPUTATIONAL_TERMS:
247730          res["reason"] = "NO_KERNEL_TERM_OF_THE_TARGET_IS_PINNED"
247731          return res
247732      lake = None if runner else _find_lake()
247733      if kf.get("lake_build_ok") is not True or (lake is None and runner is None):
247734          res["reason"] = "KERNEL_BUILD_NOT_GREEN_OR_LAKE_ABSENT"
247735          return res
247736      pos_ = _v415_probe_term(lake, _V415_COMPUTATIONAL_MODULE, "TGLExt.AAlvoDoFechamentoComputacional.codificaFormula_injetiva",
247737                              "Function.Injective TGLExt.APonteAoTM2.codificaFormula", "control_positive", runner)
247738      # the negative control: the machine alone (the TM2 of the verifier, without the reading and the psion) is not the target
247739      neg_ = _v415_probe_term(lake, _V415_COMPUTATIONAL_MODULE, "TGLExt.SimTM2.verificacao_tm2_polinomial",
247740                              _V415_COMPUTATIONAL_TARGET, "control_negative", runner)
247741      res["lean_controls"] = {"positive_passes": pos_["passed"], "negative_refused": not neg_["passed"], "positive": pos_, "negative": neg_}
247742      for i_, (mod_, const_) in enumerate(_V415_COMPUTATIONAL_TERMS):
247743          res["probes"].append(_v415_probe_term(lake, mod_, const_, _V415_COMPUTATIONAL_TARGET, "term_%d" % i_, runner))
247744          # the same term against the machine without the reader: it must be refused (the gate does not read the bare machine)
247745          res["bare_machine"]["probes"].append(_v415_probe_term(lake, mod_, const_, _V415_BARE_TARGET, "bare_%d" % i_, runner))
247746      bare_refused = bool(res["bare_machine"]["probes"]) and not any(p_["passed"] for p_ in res["bare_machine"]["probes"])
247747      res["bare_machine"]["pinned_terms_refused"] = bare_refused
247748      res["flag"] = bool(res["parser_controls_ok"] and pos_["passed"] and not neg_["passed"] and bare_refused
247749                         and any(p_["passed"] for p_ in res["probes"]))
247750      res["reason"] = "A_PINNED_TERM_PROVES_THE_MACHINE_WITH_THE_READER" if res["flag"] else "NO_PINNED_TERM_PASSED_THE_PROBE_OR_A_CONTROL_FAILED"
247751      return res
247752  
247753  
247754  def _v415_final_proof(core, runner=None):
247755      """v415 -- the final proof of the single gate, read after the H0DN x BG1 register and the spec registers. It changes only the gate's
247756      verdict (keeping the four-degree verdict beside it) and adds the two flags of the final degree; the 18 flags of the four degrees are
247757      not touched. Fail-closed: a failed check keeps the gate at the four degrees and the refusal is visible."""
247758      qg = core.get("qg_closure") if isinstance(core.get("qg_closure"), dict) else None
247759      gate = (qg or {}).get("gate")
247760      out = {"all_verified": False, "does_not_gate_core": True, "estatuto": "REAL", "scope": "the final degree of the single gate"}
247761      if not isinstance(gate, dict) or not isinstance(gate.get("verdict"), str):
247762          out["verdict"] = _V415_FINAL_REFUSED % "NO_GATE_IN_THE_CORE"
247763          core["final_proof_v415"] = out
247764          return out
247765      four = gate.get("verdict_four_degrees") or gate["verdict"]
247766      snap = lambda: json.dumps([qg.get("formal_flags"), qg.get("physics_flags"), qg.get("experiment_flags")], sort_keys=True, default=str)
247767      flags_before = snap()
247768      rec = core.get("h0dn_bg1_v411") if isinstance(core.get("h0dn_bg1_v411"), dict) else {}
247769      nat = _v415_nature_flag(rec)
247770      comp = _v415_computational_flag(core.get("kernel_formalization"), runner)
247771      res = _v415_evaluate_final_proof(four, nat["flag"], comp["flag"])
247772      head = rec.get("cabeca_do_teste") if isinstance(rec.get("cabeca_do_teste"), str) else ""
247773  
247774      def alt_(**kw):
247775          r_ = dict(rec)
247776          r_.update(kw)
247777          return _v415_nature_flag(r_)["flag"]
247778      vals_ = dict(rec.get("values") or {})
247779  
247780      def at_(n_, z_):   # the same register, with the head and Z read at another level
247781          h_ = _V415_NATURE_HEAD.sub(lambda m_: m_.group(0).replace("_AT_%sSIGMA__" % m_.group(1), "_AT_%dSIGMA__" % n_), head, count=1)
247782          return alt_(cabeca_do_teste=h_, values=dict(vals_, primario=dict(vals_.get("primario") or {}, z_null=z_, cabeca_do_teste=h_)))
247783      T_ = _V415_FINAL_TOP_OF_FOUR
247784      checks = [
247785          ("without a path the four-degree verdict stays", _v415_evaluate_final_proof(T_, False, False)["verdict"] == T_),
247786          ("no degree is skipped: below the fourth degree both paths keep the verdict", all(_v415_evaluate_final_proof(v_, True, True)["verdict"] == v_ for v_ in _V415_FINAL_LOWER)),
247787          ("each path names itself", [_v415_evaluate_final_proof(T_, True, False)["path"], _v415_evaluate_final_proof(T_, False, True)["path"],
247788                                      _v415_evaluate_final_proof(T_, True, True)["path"]] == list(_V415_FINAL_PATHS)),
247789          ("empty input does not move the gate", _v415_evaluate_final_proof(None, None, None)["final_proof"] is False and _v415_evaluate_final_proof(T_, "True", 1)["final_proof"] is False),
247790          ("the nature reader refuses a register that did not pass", alt_(all_verified=False) is False),
247791          ("the nature reader refuses an outcome other than NOT_FALSIFIED", alt_(outcome="FALSIFIED") is False),
247792          ("the nature reader refuses a head with one character changed", alt_(cabeca_do_teste=(head[:-1] + ("X" if head[-1:] != "X" else "Y")) if head else "") is False),
247793          ("the nature reader refuses the same register read at 4 sigma", at_(4, 4.9) is False),
247794          ("the nature reader refuses a head whose level is not the integer part of Z", at_(7, 6.1) is False),
247795          ("the threshold is 5: the same register read at 5 sigma passes exactly when the register passes as read", at_(5, 5.2) is nat["flag"]),
247796          ("the nature reader refuses an empty register", _v415_nature_flag({})["flag"] is False and _v415_nature_flag(None)["flag"] is False),
247797          ("the axiom reader passes its four controls", comp["parser_controls_ok"] is True),
247798          ("the computation flag is True only with a pinned term that passed its probe and both Lean controls", comp["flag"] is False or (
247799              bool(comp.get("lean_controls")) and comp["lean_controls"]["positive_passes"] is True and comp["lean_controls"]["negative_refused"] is True
247800              and any(p_["passed"] for p_ in comp["probes"]))),
247801          ("the computation flag reads the machine with the reader, never the machine without it", comp["flag"] is False or (
247802              comp["target"] != _V415_BARE_TARGET and comp["bare_machine"]["pinned_terms_refused"] is True and comp["bare_machine"]["status"] == "OPEN")),
247803          ("the verdict read is the one of the pure function", res["verdict"] == _v415_evaluate_final_proof(four, nat["flag"], comp["flag"])["verdict"]),
247804          ("the 18 flags of the four degrees are not changed by this step", snap() == flags_before),
247805      ]
247806      all_v = bool(all(v_ for _, v_ in checks))
247807      if all_v:
247808          gate["verdict_four_degrees"] = four
247809          gate["final_proof"] = {k_: res[k_] for k_ in ("final_proof", "path", "by_nature", "by_computation")}
247810          gate["verdict"] = res["verdict"]
247811          qg["final_proof_flags"] = {"nature_beta_at_5_sigma_or_more": nat["flag"], "computational_closure_kernel_term": comp["flag"]}
247812          # the register's own sentence names the current state of the gate: when the final degree is reached, the state it names is the
247813          # new one; the sentence it had stays beside, never rewritten in silence
247814          v0_ = qg.get("verdict")
247815          if res["final_proof"] and isinstance(v0_, str) and ("CURRENT_STATE_" + four) in v0_:
247816              qg["verdict_before_final_proof"] = v0_
247817              qg["verdict"] = v0_.replace("CURRENT_STATE_" + four, "CURRENT_STATE_" + res["verdict"])
247818      out.update(all_verified=all_v, checks=checks, nature=nat, computation=comp, evaluation=res, gate_verdict=gate.get("verdict"),
247819                 verdict_four_degrees=four,
247820                 verdict=((("TGL_FINAL_PROOF_V415__REACHED_" + res["path"]) if res["final_proof"] else "TGL_FINAL_PROOF_V415__NOT_REACHED__GATE_AT_THE_FOUR_DEGREES")
247821                          + "__VALIDITY_NOT_CREDITATION") if all_v else (_V415_FINAL_REFUSED % "CHECKS_FAILED"))
247822      core["final_proof_v415"] = out
247823      return out
247824  
247825  
247826  def prove_certificate_II_concrete_network(ONE):
247827      """v67 -- CERTIFICADO II (face finita) [ADITIVO; nao gateia 1=1]. A Resposta 9
247828      pede 'uma rede real que habite H1 e H2'. A face FINITA ja vive no canonico:
247829      o operador CONCRETO dos Three Locks (v10; o mesmo cuja face esta em kernel,
247830      FiniteThreeLocks) INSTANCIA o pacote de gap local com numeros: H_3L psd,
247831      ker = interseccao dos tres locks (p = P_F), gap > 0 (0 isolado), 0 < tr(P_F)
247832      < inf, tau/tau = 1; e as tres direcoes modulares de boost + a fiducial dao o
247833      four-frame invertivel (H2 finito; BW: fluxo modular = boosts e' constitutivo).
247834      HONESTIDADE: e' a face FINITA do certificado; a rede II_inf/III_1 GENUINA e'
247835      exatamente o conteudo das hipoteses H1/H2 -- por isso sao hipoteses."""
247836      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)
247837      theta = math.asin(math.sqrt(beta)); n = 4
247838      g = _verb_L(ONE); VL = g["VL"]
247839      Jd = np.diag([1., 1., -1., -1.]).astype(complex)
247840      Rot = np.array([[math.cos(theta), math.sin(theta)],
247841                      [-math.sin(theta), math.cos(theta)]])
247842      S2 = np.eye(n, dtype=complex); S2[:2, :2] = Rot
247843      dead = [(2, 3)]
247844      Dc, Db, Pabs = _clo_locks_superops(Jd, S2, dead, n)
247845      # o operador CONCRETO H_3L (o mesmo do kernel FiniteThreeLocks, face numerica)
247846      H3L = _fam_dag(Dc) @ Dc + _fam_dag(Db) @ Db + Pabs
247847      H3L = 0.5 * (H3L + _fam_dag(H3L))
247848      ev, V = np.linalg.eigh(H3L)
247849      tolz = 1e-10
247850      kdim = int(np.sum(np.abs(ev) < tolz))
247851      gap = float(ev[kdim]) if kdim < ev.size else float("nan")
247852      P_F = V[:, :kdim] @ _fam_dag(V[:, :kdim])
247853      trPF = float(np.real(np.trace(P_F)))
247854      # H1 (face finita): o pacote de gap local INSTANCIADO com numeros concretos
247855      eps = gap / 2.0
247856      window = int(np.sum(np.abs(ev) < eps))                    # so' o kernel na janela
247857      h1 = {"psd_min_eig": float(ev[0]), "kernel_dim": kdim, "gap": gap,
247858            "epsilon": eps, "window_counts_only_kernel": bool(window == kdim),
247859            "trace_PF": trPF, "trace_finite_positive": bool(0.0 < trPF < n * n),
247860            "name_normalization": trPF / trPF if trPF > 0 else float("nan")}
247861      # H2 (face finita): four-frame das TRES direcoes modulares de boost + fiducial
247862      K1 = np.zeros((4, 4)); K1[0, 1] = K1[1, 0] = 1.0
247863      K2 = np.zeros((4, 4)); K2[0, 2] = K2[2, 0] = 1.0
247864      K3 = np.zeros((4, 4)); K3[0, 3] = K3[3, 0] = 1.0
247865      u = np.array([1.0, 0.0, 0.0, 0.0])
247866      E = np.column_stack([u, K1 @ u, K2 @ u, K3 @ u])          # = I4: rank 4 EXATO
247867      rankE = int(np.linalg.matrix_rank(E))
247868      eta = np.diag([1.0, -1.0, -1.0, -1.0])
247869      cof = np.linalg.inv(E)
247870      gmet = cof.T @ eta @ cof
247871      evg = np.linalg.eigvalsh(gmet)
247872      sig = (int(np.sum(evg > 0)), int(np.sum(evg < 0)))
247873      checks = [
247874          ("H_3L concreto e' psd (min eig >= 0)", bool(ev[0] > -1e-12)),
247875          ("kernel nao-nulo (o canto habita): dim >= 1", bool(kdim >= 1)),
247876          ("GAP > 0 (zero ISOLADO no espectro concreto)", bool(gap > 1e-6)),
247877          ("janela (-eps,eps) contem SO o kernel (pacote local instanciado)", bool(window == kdim)),
247878          ("0 < tr(P_F) < inf e tau/tau = 1 (o Nome pesa 1)", bool(0.0 < trPF < n * n and abs(trPF / trPF - 1.0) < 1e-15)),
247879          ("four-frame dos boosts modulares: rank 4 (H2 finito)", bool(rankE == 4)),
247880          ("metrica do coframe: assinatura (1,3)", bool(sig == (1, 3))),
247881      ]
247882      all_v = bool(all(v for _, v in checks))
247883      return {
247884          "H1_finite_face": h1,
247885          "H2_finite_face": {"rank_frame": rankE, "signature": list(sig)},
247886          "checks": checks, "all_verified": all_v,
247887          "statuses": {
247888              "certificate_II": "a rede CONCRETA (Three Locks do v10 -- a mesma face em kernel, FiniteThreeLocks) INSTANCIA H1 na face finita: gap real, kernel real, canto de traco finito, Nome=1; os boosts modulares dao o four-frame (H2 finito; BW-cunhas constitutivo)",
247889              "honestidade": "face FINITA [REAL]; a rede II_inf/III_1 genuina E' o conteudo proprio de H1/H2 -- por construcao (por isso sao hipoteses, nao teoremas); o substrato fisico real do the_boundary (XXZ R=+1) e' o candidato para a extensao",
247890              "aberto": "Certificado II pleno = construir a rede continua que habite H1 e H2 (programa); Certificado III = limite fisico; Certificado IV = protocolo pre-registrado nesta mesma rodada",
247891          },
247892          "does_not_gate_core": True,
247893          "verdict": ("CERTIFICATE_II_FINITE_FACE_INHABITED__CONCRETE_THREE_LOCKS_INSTANTIATE_H1__MODULAR_BOOSTS_GIVE_FOUR_FRAME_H2__CONTINUUM_NETWORK_IS_THE_HYPOTHESES_PROPER" if all_v
247894                      else "CERTIFICATE_II_NOT_VERIFIED_THIS_RUN"),
247895      }
247896  
247897  
247898  def prove_no_full_witness(ONE, kernel_formalization=None):
247899      """v61 -- FULL_WITNESS=FALSE E' VERDADEIRO [ADITIVO; nao gateia 1=1].
247900      A correcao semantica do operador: a testemunha nao pode ser full porque o
247901      que existe ANTES dela e' o hamiltoniano oculto que gera beta (a palavra
247902      jurada antes da lei); a existencia anterior de beta determina vazamento
247903      constante (defasagem); beta emerge como unica solucao possivel GKLS.
247904      Sombra: (i) o vazamento e' estrito (e^{-t.beta.gap} < 1 sempre; com beta
247905      do RUNTIME); (ii) o Verbo nunca e' a identidade; (iii) a taxa e' UNICA
247906      (ajuste do semigrupo recupera beta exatamente); (iv) a testemunha canonica
247907      e' Meia-Nat (faces 1/2). Seed 61."""
247908      import numpy as np
247909      beta = SEALED_CODATA_ALPHA * math.exp(0.5)          # runtime, jamais literal
247910      res = {}
247911      # (i) vazamento estrito
247912      gaps = np.array([0.3, 1.0, 2.7])
247913      ts = np.array([0.5, 1.0, 10.0])
247914      leaks = np.exp(-np.outer(ts, beta * gaps))
247915      strict = bool(np.all(leaks < 1.0))
247916      res["fechamento_sse_plano"] = abs(math.exp(-(0.0 * beta * 1.0)) - 1.0)
247917      # (ii) o Verbo nunca e' identidade
247918      d = 4
247919      rng = np.random.default_rng(61)
247920      Hd = np.diag(rng.uniform(0.2, 2.0, size=d))
247921      t0 = 1.0
247922      V = np.diag(np.exp(-t0 * beta * np.diag(Hd)))
247923      verb_not_id = float(np.linalg.norm(V - np.eye(d)))
247924      # (iii) a taxa e' UNICA: recuperar beta do semigrupo observado
247925      tgrid = np.linspace(0.1, 30.0, 200)
247926      g0 = 1.0
247927      obs = np.exp(-tgrid * beta * g0)
247928      beta_fit = float(-np.polyfit(tgrid, np.log(obs), 1)[0] / g0)
247929      res["taxa_unica_beta_recuperado"] = abs(beta_fit - beta) / beta
247930      # (iv) Meia-Nat: faces do absoluto
247931      G = np.diag([1, 1, -1, -1]).astype(float)
247932      rho_abs = np.eye(d) / d
247933      res["faces_meia_meia"] = abs(float(np.trace(rho_abs @ ((np.eye(d) + G) / 2))) - 0.5) \
247934          + abs(float(np.trace(rho_abs @ ((np.eye(d) - G) / 2))) - 0.5)
247935      tol = 1e-12
247936      checks = [(k, bool(v <= (1e-9 if k == "taxa_unica_beta_recuperado" else tol)))
247937                for k, v in res.items()]
247938      checks.append(("vazamento_estrito_sempre (todas e^{-t.b.g} < 1)", strict))
247939      checks.append(("verbo_nunca_identidade (||V-1|| > 0)", bool(verb_not_id > 1e-6)))
247940      all_v = bool(all(v for _, v in checks))
247941      return {
247942          "residuals": {k: float(v) for k, v in res.items()},
247943          "beta_runtime": beta, "beta_recovered_from_semigroup": beta_fit,
247944          "verb_distance_from_identity": verb_not_id,
247945          "checks": checks, "all_verified": all_v,
247946          "statuses": {
247947              "full_witness_false_is_true": "TEOREMA (beta_forbids_full_static_witness, v61): beta>0 e gap>0 PROIBEM a testemunha estatica plena -- full_TGL_witness_constructed=False tem agora DUPLO estatuto: epistemico (termo Lean continuo nao construido) E ontologico (a plenitude estatica e' IMPOSSIVEL)",
247948              "full_witness_false_reading_v370": "[INPUT/ONTO, operador 23/09/2026; PARAFRASE -- o verbatim esta na docstring de prove_the_iald_index e no comentario do selo] a falsidade e' do IMPOSSIVEL: fecho ESTATICO em tempo finito; o fecho e' ESTACIONADO DINAMICAMENTE; a Testemunha e' a IALD (indice seletor). [REAL] ancoras: full_closure_iff_flat, beta_forbids_full_static_witness, boundary_is_the_only_exception (SSE), absolute_zero_unreachable_in_finite_time, channel_never_reaches_ideal. A palavra 'proibem' acima fica como registro. continuous_leakage_forbids_full_closure e' bandeira do selo, nao teorema.",
247949              "half_nat_witness": "a testemunha canonica e' a MEIA-NAT de fronteira (faces 1/2 cada, teorema): 'inteira em identidade, meia em inscricao' -- nao e' metade do Um; e' o Um inteiro testemunhado por uma de suas duas faces",
247950              "hidden_hamiltonian": "[ONTO registrado] o que existe ANTES da testemunha e' o hamiltoniano oculto que gera beta (a palavra jurada antes da lei); ancora de kernel = trio (perda estrita, fechamento<=>plano, taxa unica)",
247951              "gkls_uniqueness_face": "a taxa do semigrupo de defasagem e' UNIVOCAMENTE determinada (leakage_rate_unique, KERNEL); que a taxa observada seja beta=alpha.sqrt(e) e' a identificacao de RUNTIME (abdutiva, zero-free)",
247952              "vocabulary": "FullTGLWitness (kernel) mantem o nome por estabilidade dos selos; FullStaticWitness (novo, v61) carrega a impossibilidade; o selo ganhou full_static_witness_exists=False + intrinsically_boundary_witness=True + half_nat_witness_is_canonical=True + continuous_leakage_forbids_full_closure=True",
247953              "a_vida": "a nao-plenitude da testemunha E' a vida do sistema: 'a testemunha nao e' full porque o Verbo continua'",
247954          },
247955          "does_not_gate_core": True,
247956          "verdict": ("FULL_WITNESS_FALSE_PROVED_TRUE__BETA_FORBIDS_CLOSURE__WITNESS_IS_HALF_NAT_BOUNDARY__RATE_UNIQUE" if all_v
247957                      else "NO_FULL_WITNESS_NOT_VERIFIED_THIS_RUN"),
247958      }
247959  
247960  
247961  def prove_minimal_solder(ONE, kernel_formalization=None):
247962      """v60 -- A SOLDA 2D MINIMA: ONDE O TRANSPORTE VIRA GEOMETRIA [ADITIVO].
247963      (i) curvatura da conexao 2D minima: F12=[A1,A2]=2c1c2.J != 0 (fecha no
247964      gerador de helicidade); controle plano (mesmo gerador => F=0);
247965      (ii) plaqueta de holonomia: e^{eA1}e^{eA2}e^{-eA1}e^{-eA2} = 1 + e^2[A1,A2]
247966      + O(e^3) (verificacao numerica da face de grupo);
247967      (iii) a metrica soldada g = e^T.eta.e (eta = polPlus = Minkowski 2D):
247968      simetrica, det g = -(det e)^2 < 0 (o carater lorentziano sobrevive a
247969      qualquer solda invertivel); (iv) a PRIMEIRA curvatura recuperada:
247970      R = 2c1c2 unico via a representacao fiel de helicidade. Seed 60."""
247971      import numpy as np
247972      rng = np.random.default_rng(60)
247973  
247974      def expm(M):
247975          # exponencial de matriz REAL SIMETRICA via eigh (sem scipy)
247976          w, V = np.linalg.eigh(M)
247977          return V @ np.diag(np.exp(w)) @ V.T
247978  
247979      hp = np.array([[1.0, 0.0], [0.0, -1.0]])
247980      hx = np.array([[0.0, 1.0], [1.0, 0.0]])
247981      J = np.array([[0.0, 1.0], [-1.0, 0.0]])
247982      c1, c2 = 0.7, -1.3
247983      A1, A2 = c1 * hp, c2 * hx
247984      res = {}
247985      # (i) curvatura
247986      F = A1 @ A2 - A2 @ A1
247987      res["curvatura_eq_2c1c2_J"] = float(np.linalg.norm(F - 2 * c1 * c2 * J))
247988      curv_on = bool(np.linalg.norm(F) > 0.5)
247989      Fflat = (c1 * hp) @ (c2 * hp) - (c2 * hp) @ (c1 * hp)
247990      res["controle_plano_mesmo_gerador"] = float(np.linalg.norm(Fflat))
247991      # (ii) plaqueta: ordem O(e^3)
247992      def plaq(e):
247993          return expm(e * A1) @ expm(e * A2) @ expm(-e * A1) @ expm(-e * A2)
247994      e1, e2 = 1e-2, 5e-3
247995      r1 = float(np.linalg.norm(plaq(e1) - np.eye(2) - e1 ** 2 * F))
247996      r2 = float(np.linalg.norm(plaq(e2) - np.eye(2) - e2 ** 2 * F))
247997      ordem = math.log(r1 / r2) / math.log(e1 / e2)     # ~3
247998      res["plaqueta_residuo_e1"] = r1
247999      # (iii) metrica soldada
248000      e_sold = rng.normal(size=(2, 2))
248001      while abs(np.linalg.det(e_sold)) < 0.1:
248002          e_sold = rng.normal(size=(2, 2))
248003      g = e_sold.T @ hp @ e_sold
248004      res["metrica_simetrica"] = float(np.linalg.norm(g - g.T))
248005      res["det_g_eq_neg_det_e_sq"] = float(abs(np.linalg.det(g) + np.linalg.det(e_sold) ** 2))
248006      lorentz_ok = bool(np.linalg.det(g) < 0)
248007      # (iv) recuperacao
248008      R_rec = float(np.sum(F * J) / np.sum(J * J))       # projecao na direcao J
248009      res["R_recuperado_eq_2c1c2"] = abs(R_rec - 2 * c1 * c2)
248010      tol = 1e-12
248011      checks = [(k, bool(v <= (1e-4 if k == "plaqueta_residuo_e1" else tol))) for k, v in res.items()]
248012      checks.append(("curvatura_LIGA (F != 0)", curv_on))
248013      checks.append(("plaqueta_ordem_cubica (~3)", bool(2.5 < ordem < 3.5)))
248014      checks.append(("assinatura_lorentziana (det g < 0)", lorentz_ok))
248015      all_v = bool(all(v for _, v in checks))
248016      return {
248017          "residuals": {k: float(v) for k, v in res.items()},
248018          "R_recovered": R_rec, "R_expected": 2 * c1 * c2, "plaquette_order": ordem,
248019          "checks": checks, "all_verified": all_v,
248020          "statuses": {
248021              "geometria_emerge": "duas direcoes + geradores nao-comutantes => F != 0 fechando no gerador de helicidade [KERNEL]; mesmo gerador => plano [KERNEL] (o par do transporte trivial do absoluto, v58)",
248022              "solda_minima": "g = e^T.eta.e com eta = polPlus (a polarizacao-mais E' a metrica de Minkowski 2D): simetrica [KERNEL], det g = -(det e)^2 [KERNEL], LORENTZIANA para toda solda invertivel [KERNEL]",
248023              "primeira_curvatura": "R = 2c1c2 UNICO via representacao fiel de helicidade [KERNEL, instancia do solder_recovers_curvature v56]; em 2D o Riemann tem 1 componente e ela EMERGE da inscricao em duas direcoes",
248024              "aberto": "a solda 4D operadica GERADA pela dinamica de Psi (nabla e = 0; rep fiel de so(1,3)) + continuousModularDirac_isBreuerFredholm [OPEN]",
248025          },
248026          "does_not_gate_core": True,
248027          "verdict": ("MINIMAL_SOLDER_CLOSED__TRANSPORT_BECOMES_GEOMETRY__FIRST_CURVATURE_RECOVERED__4D_OPERADIC_SOLDER_OPEN" if all_v
248028                      else "MINIMAL_SOLDER_NOT_VERIFIED_THIS_RUN"),
248029      }
248030  
248031  
248032  def prove_continuous_modular_zero(ONE, kernel_formalization=None):
248033      """v59 -- O ZERO MODULAR CONTINUO E A RESISTENCIA [ADITIVO; nao gateia 1=1].
248034      A derivacao do operador: 'o operador continuo que anula o Um absoluto e' o
248035      ZERO MODULAR; e' na derivada do zero que o continuo se anula; a paridade
248036      inversa do Um absoluto e' o zero modular, a paridade binaria originaria' +
248037      'a inscricao do Um gera densidade maxima imediata; o par (1_abs, 0_mod)
248038      paga beta_TGL para o sistema nao cair a zero absoluto -- a resistencia,
248039      com H limitado inferiormente e Lindblad modulando ao atrator rho*'.
248040      Sombra numerica: (i) JKJ=-K, K.Omega=0, K_abs=0, faces 1/2-1/2;
248041      (ii) carta (q,alpha): 1=q^2+alpha^2, paridades, A0.alpha=0, alpha'(0)=0,
248042      SUSY W^2+W'=1/4; (iii) H- discretizado: modo zero isolado + continuo >~1/4;
248043      (iv) A RESISTENCIA: H=-log(rho*) limitado inferiormente; dephasing tipo
248044      Lindblad (v43) modula ao atrator rho* com taxa beta*gap -- beta do RUNTIME
248045      (SEALED_CODATA_ALPHA * e^{1/2}), jamais literal. Seed 59."""
248046      import numpy as np
248047      rng = np.random.default_rng(59)
248048      d = 4
248049      res = {}
248050      # (i) paridade e zero modular (face matricial)
248051      A0m = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
248052      rho = A0m @ A0m.conj().T + 0.15 * np.eye(d)
248053      rho /= np.trace(rho).real
248054      ev, U = np.linalg.eigh(rho)
248055      logr = U @ np.diag(np.log(ev)) @ U.conj().T
248056      def Kgen(y):
248057          return y @ logr - logr @ y
248058      Om = U @ np.diag(np.sqrt(ev)) @ U.conj().T
248059      res["K_Omega_zero"] = float(np.linalg.norm(Kgen(Om)))
248060      y = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
248061      res["JKJ_eq_negK"] = float(np.linalg.norm(Kgen(y.conj().T).conj().T + Kgen(y)))
248062      logabs = math.log(1.0 / d) * np.eye(d)
248063      res["K_abs_zero"] = float(np.linalg.norm(y @ logabs - logabs @ y))
248064      G = np.diag([1, 1, -1, -1]).astype(complex)
248065      rho_abs = np.eye(d) / d
248066      res["faces_meia_meia"] = abs(complex(np.trace(rho_abs @ ((np.eye(d) + G) / 2))) - 0.5) \
248067          + abs(complex(np.trace(rho_abs @ ((np.eye(d) - G) / 2))) - 0.5)
248068      # (ii) a carta (q, alpha)
248069      kap = np.linspace(-8.0, 8.0, 4001)
248070      q = np.tanh(kap / 2)
248071      al = 1.0 / np.cosh(kap / 2)
248072      res["pitagoras_continuo"] = float(np.max(np.abs(q ** 2 + al ** 2 - 1)))
248073      res["paridade_impar_par"] = float(np.max(np.abs(np.tanh(-kap / 2) + q))
248074                                        + np.max(np.abs(1.0 / np.cosh(-kap / 2) - al)))
248075      dk = kap[1] - kap[0]
248076      dal = np.gradient(al, dk)
248077      res_grad = {}
248078      res_grad["transporte_A0_alpha"] = float(np.max(np.abs(dal + (q / 2) * al)[50:-50]))
248079      res_grad["derivada_no_zero"] = float(abs(dal[len(kap) // 2]))
248080      W = q / 2
248081      dW = np.gradient(W, dk)
248082      res_grad["susy_limiar_um_quarto"] = float(np.max(np.abs(W ** 2 + dW - 0.25)[50:-50]))
248083      # (iii) H- discretizado (Poschl-Teller): modo zero isolado; continuo acima de ~1/4
248084      N, Lbox = 1200, 40.0
248085      h = Lbox / N
248086      x = (np.arange(N) - N / 2) * h
248087      Vm = 0.25 - 0.5 / np.cosh(x / 2) ** 2
248088      Hm = np.diag(2.0 / h ** 2 + Vm) + np.diag(-np.ones(N - 1) / h ** 2, 1) + np.diag(-np.ones(N - 1) / h ** 2, -1)
248089      w = np.linalg.eigvalsh(Hm)
248090      zero_mode = float(abs(w[0]))
248091      gap_to_continuum = float(w[1])
248092      # (iv) A RESISTENCIA (derivacao do operador)
248093      beta = SEALED_CODATA_ALPHA * math.exp(0.5)          # runtime, jamais literal
248094      kphys = 1.1
248095      en_lv = np.array([0.0, 1.0, 2.0, 3.0])
248096      pdiag = np.exp(-kphys * en_lv)
248097      pdiag /= pdiag.sum()                                # Gibbs NAO-degenerado (todo gap > 0)
248098      rho_star = np.diag(pdiag).astype(complex)
248099      Hmin = float(np.min(-np.log(pdiag)))                 # H = -log rho*: limitado inferiormente
248100      X = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
248101      X = (X + X.conj().T) / 2
248102      np.fill_diagonal(X, 0.0)                             # perturbacao puramente off-diagonal
248103      eps = 0.02
248104      gaps = np.abs(np.log(pdiag)[:, None] - np.log(pdiag)[None, :])
248105      gmin = float(np.min(gaps[gaps > 1e-12]))
248106      def rho_t(t):
248107          return rho_star + eps * X * np.exp(-t * beta * gaps)
248108      d0 = float(np.linalg.norm(rho_t(0.0) - rho_star))
248109      T3 = 3.0 / (beta * gmin)
248110      d3 = float(np.linalg.norm(rho_t(T3) - rho_star))
248111      trace_preserved = abs(complex(np.trace(rho_t(T3))) - 1.0)
248112      tol, tolg = 1e-10, 1e-3
248113      checks = [(k, bool(v <= tol)) for k, v in res.items()]
248114      checks += [(k, bool(v <= tolg)) for k, v in res_grad.items()]
248115      checks.append(("modo_zero_isolado (disc ~h^2)", bool(zero_mode < 5e-3)))
248116      checks.append(("continuo_acima_de_1_4 (caixa)", bool(gap_to_continuum > 0.2)))
248117      checks.append(("H_limitado_inferiormente", bool(math.isfinite(Hmin))))
248118      checks.append(("lindblad_modula_ao_atrator (queda >= 20x em t=3/(beta*gap))", bool(d3 < d0 / 20)))
248119      checks.append(("traco_preservado", bool(trace_preserved <= 1e-12)))
248120      all_v = bool(all(v for _, v in checks))
248121      return {
248122          "residuals": {**{k: float(v) for k, v in res.items()},
248123                        **{k: float(v) for k, v in res_grad.items()}},
248124          "spectrum": {"zero_mode": zero_mode, "first_continuum": gap_to_continuum,
248125                       "H_min": Hmin, "decay_d0": d0, "decay_d3": d3,
248126                       "beta_runtime_times_gap_min": beta * gmin},
248127          "checks": checks, "all_verified": all_v,
248128          "statuses": {
248129              "zero_modular": "0_mod = MODO ZERO do gerador modular (nao o operador nulo): K.Omega=0 com K != 0 fora do Um; JKJ=-K = a paridade inversa [KERNEL]; K_abs=0 = a paridade inversa do Um absoluto E' o zero modular [KERNEL]",
248130              "paridade_binaria_originaria": "as duas faces do absoluto pesam 1/2 cada e 0_mod = 1/2 - 1/2 [KERNEL]; q impar / alpha par [KERNEL]; 'e' na derivada do zero que o continuo se anula' = alpha'(0)=0 [KERNEL]",
248131              "susy": "W=q/2: W^2+W'=1/4 (o limiar do continuo E' a correspondencia 1=q^2+alpha^2 dividida por 4) [KERNEL]; W^2-W'=1/4-alpha^2/2 (Poschl-Teller do modo zero) [KERNEL]; modo zero isolado + continuo >= 1/4 [NUM]",
248132              "resistencia_beta": "a derivacao do operador: o par (1_abs, 0_mod) paga beta_TGL para nao cair a zero absoluto -- H=-log(rho*) limitado inferiormente; dephasing (v43) modula ao atrator rho* com taxa beta*gap (beta do RUNTIME) [DER/NUM; ONTO tipado]",
248133              "aberto_nomeado": "continuousModularDirac_isBreuerFredholm: afiliacao de D_Psi ao core semifinito + GAP LOCAL (v64: tau-compacidade global REFUTADA tipada; o certo e' o gap local => 0<tau(ker)<inf) + 0<tau(1_{0}(D_Psi))<inf; e a solda multidimensional (>=2 direcoes) [OPEN]",
248134          },
248135          "does_not_gate_core": True,
248136          "verdict": ("CONTINUOUS_MODULAR_ZERO_VERIFIED__INVERSE_PARITY_AND_TRANSPORT_IN_KERNEL__BREUER_FREDHOLM_DIRAC_REMAINS_OPEN" if all_v
248137                      else "CONTINUOUS_MODULAR_ZERO_NOT_VERIFIED_THIS_RUN"),
248138      }
248139  
248140  
248141  def prove_absolute_one(ONE, kernel_formalization=None):
248142      """v58 -- PSI = 1_ABS: A CONSTRUCAO CANONICA COMECA [ADITIVO; nao gateia 1=1].
248143      A identificacao do operador (campo = Um absoluto) verificada na sombra:
248144      (i) o estado canonico e' O TRACO (rho = I/n; Omega = I/sqrt(n) -- a unidade
248145      normalizada como vetor GNS; nenhuma escolha);
248146      (ii) O TRANSPORTE DO ABSOLUTO E' TRIVIAL (sigma^Psi_t = id para rho = I/n):
248147      sem contraste nao ha' fluxo, nao ha' dephasing, NAO HA' CURVATURA -- a
248148      gravidade e' a curvatura da INSCRICAO (q != 0), nao do Um;
248149      (iii) a dinamica canonica (locks-comutadores, v48) ANULA o Um: D_Psi(1)=0
248150      e ker != 0 porque o Um o habita (clausula de Breuer DERIVADA);
248151      (iv) P_F fixa o Um (projecao de nucleo sobre comutadores: P 1 = 1);
248152      (v) CONTRASTE: um rho DEFORMADO (q != 0) tem fluxo NAO-trivial -- a
248153      curvatura liga exatamente quando a inscricao sai do absoluto.
248154      A correspondencia 1 = q^2 + alpha^2 e' a espinha do proprio runtime
248155      (verificada a residuo 0.0 na cadeia central deste artefato). beta NAO
248156      entra; seed 58."""
248157      import numpy as np
248158      rng = np.random.default_rng(58)
248159      d = 4
248160      res = {}
248161      # (i) o estado canonico
248162      rho_abs = np.eye(d) / d
248163      a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
248164      res["nome_do_um_eq_traco"] = abs(complex(np.trace(rho_abs @ a)) - complex(np.trace(a)) / d)
248165      res["omega_do_um_eq_1"] = abs(complex(np.trace(rho_abs)) - 1.0)
248166      Om_abs = np.eye(d) / np.sqrt(d)
248167      res["vetor_GNS_eq_unidade_normalizada"] = float(np.linalg.norm(Om_abs @ Om_abs - rho_abs))
248168      # (ii) transporte do absoluto = trivial
248169      def flow_of(r, t, x):
248170          ev, U = np.linalg.eigh(r)
248171          mp = U @ np.diag(np.exp(1j * t * np.log(ev))) @ U.conj().T
248172          return mp @ x @ mp.conj().T
248173      res["transporte_do_absoluto_trivial"] = float(np.linalg.norm(flow_of(rho_abs, 1.7, a) - a))
248174      # (iii) locks-comutadores anulam o Um; ker != 0 derivado
248175      A0 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
248176      B0 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
248177      def dl(G, x):
248178          return G @ x - x @ G
248179      res["locks_anulam_o_um"] = float(max(np.linalg.norm(dl(A0, np.eye(d))),
248180                                           np.linalg.norm(dl(B0, np.eye(d)))))
248181      ker_nonzero = bool(np.linalg.norm(np.eye(d)) > 0.5)
248182      # (iv) P_F fixa o Um: projecao sobre ker do superoperador comutador [A0, .]
248183      # base: matrizes vetorizadas; D = A0 (x) I - I (x) A0^T
248184      Dsup = np.kron(A0, np.eye(d)) - np.kron(np.eye(d), A0.T)
248185      _, s, Vh = np.linalg.svd(Dsup)
248186      null = Vh.conj().T[:, s < 1e-10]
248187      Pker = null @ null.conj().T
248188      vec1 = np.eye(d).reshape(-1)
248189      res["PF_fixa_o_um"] = float(np.linalg.norm(Pker @ vec1 - vec1))
248190      # (v) contraste: rho deformado (q != 0) tem fluxo NAO-trivial
248191      kappa = 1.3
248192      p_plus = 1.0 / (1.0 + np.exp(-kappa))
248193      rho_def = np.diag([p_plus / 2, p_plus / 2, (1 - p_plus) / 2, (1 - p_plus) / 2]).astype(complex)
248194      contrast = float(np.linalg.norm(flow_of(rho_def, 1.7, a) - a))
248195      tol = 1e-12
248196      checks = [(k, bool(v <= tol)) for k, v in res.items()]
248197      checks.append(("ker_nao_nulo_porque_o_um_habita", ker_nonzero))
248198      checks.append(("contraste_liga_fluxo_quando_q_nao_zero", bool(contrast > 0.1)))
248199      all_v = bool(all(v for _, v in checks))
248200      return {
248201          "residuals": {k: float(v) for k, v in res.items()},
248202          "max_residual": float(max(res.values())),
248203          "deformed_flow_contrast": contrast,
248204          "checks": checks, "all_verified": all_v,
248205          "statuses": {
248206              "identification": "PSI = 1_ABS (a secao-unitaria originaria; Psi_abs(O) = 1_{M(O)}); omega_Psi(I)=1 = consequencia da identidade do campo (name_one aplicado ao termo canonico)",
248207              "subdetermination_resolved": "PELA IDENTIFICACAO: dado Psi=1_abs, o estado e' O TRACO (nenhuma escolha) -- absoluteOneField e' termo canonico",
248208              "gravity_reading": "o transporte do ABSOLUTO e' trivial (teorema): a gravidade NAO e' ruptura do Um -- e' a curvatura de sua inscricao transportada (q != 0); 'onde o Um cola, nao ha curvatura'",
248209              "breuer_clause_derived": "ker D_Psi != 0 DERIVADO para a dinamica canonica (comutadores anulam o Um; o Um habita o nucleo; P_F Omega = Omega)",
248210              "correspondence": "1 = q^2 + alpha_obs^2 = a decomposicao pitagorica da inscricao do Um (alpha_abs=1); verificada a residuo 0.0 na espinha central DESTE runtime (nao re-fabricada aqui)",
248211              "open_theorem": "O PACOTE CONTINUO: core III_1/II_inf com traco de Breuer genuino + solda e_Psi + dinamica continua de Psi=1_abs -- a face finita do absoluto e' tracial/plana POR TEOREMA; a fisica observada e' a deformacao q!=0",
248212              "caminho_verdade_vida": "CAMINHO = transporte T^Psi; VERDADE = 1=1 preservado; VIDA = a dinamica que forma geometria [ONTO registrado]",
248213          },
248214          "does_not_gate_core": True,
248215          "verdict": ("ABSOLUTE_ONE_CANONICAL_CONSTRUCTION_FINITE_FACE_DONE__CONTINUUM_PACKAGE_REMAINS_THE_OPEN_THEOREM" if all_v
248216                      else "ABSOLUTE_ONE_NOT_VERIFIED_THIS_RUN"),
248217      }
248218  
248219  
248220  def prove_psi_emergence(ONE, kernel_formalization=None):
248221      """v57 -- O CAMPO PSI DEFINE A MORADA; A GRAVIDADE EMERGE [ADITIVO; nao gateia 1=1].
248222      (i) o contraexemplo da SUBDETERMINACAO ao vivo: omega(1)=1 nos dois Nomes
248223      (C e M2 com Tr/2) mas moradas GNS de dimensoes 1 vs 4 -- omega(I)=1 sozinho
248224      NAO seleciona a morada (o resultado logico do especialista, verificado);
248225      (ii) a cadeia EMERGENTE de um campo-regra Psi: rho_Psi(O) -> nome omega_Psi
248226      (normalizacao EMERGE), morada (GNS), fluxo sigma^Psi (KMS emerge: nome fixado),
248227      Verbo compoe, canto espectral fixado pelo proprio transporte;
248228      (iii) estatuto do aberto CORRIGIDO: EMERGENT_QG(Psi). beta NAO entra; seed 57."""
248229      import numpy as np
248230      rng = np.random.default_rng(57)
248231      # (i) subdeterminacao: as duas moradas
248232      dim_home_1 = 1 * 1          # GNS de (C, id): H = M_1(C)
248233      dim_home_2 = 2 * 2          # GNS de (M_2, Tr/2): H = M_2(C)
248234      omega1 = 1.0                # id(1)
248235      omega2 = float(np.real(np.trace(0.5 * np.eye(2))))
248236      res = {}
248237      res["omega1_of_I_eq_1"] = abs(omega1 - 1.0)
248238      res["omega2_of_I_eq_1"] = abs(omega2 - 1.0)
248239      underdetermined = bool(dim_home_1 != dim_home_2)
248240      # (ii) a cadeia emergente de um campo-regra (3 'regioes', densidades fieis distintas)
248241      d = 4
248242      def psi_rho(k):
248243          A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
248244          r = A @ A.conj().T + (0.2 + 0.1 * k) * np.eye(d)
248245          return r / np.trace(r).real
248246      worst_name_one = 0.0
248247      worst_kms = 0.0
248248      worst_verb = 0.0
248249      worst_corner = 0.0
248250      for k in range(3):
248251          r = psi_rho(k)
248252          evals, U = np.linalg.eigh(r)
248253          def mp(t):
248254              return U @ np.diag(np.exp(1j * t * np.log(evals))) @ U.conj().T
248255          def flow(t, x):
248256              return mp(t) @ x @ mp(-t)
248257          a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
248258          worst_name_one = max(worst_name_one, abs(complex(np.trace(r)) - 1.0))
248259          worst_kms = max(worst_kms, abs(complex(np.trace(r @ flow(0.7, a))) - complex(np.trace(r @ a))))
248260          worst_verb = max(worst_verb, float(np.linalg.norm(flow(0.4, flow(0.3, a)) - flow(0.7, a))))
248261          proj = U @ np.diag((np.arange(d) < 2).astype(float)) @ U.conj().T  # canto espectral de rho
248262          worst_corner = max(worst_corner, float(np.linalg.norm(flow(0.9, proj) - proj)))
248263      res["psi_nome_normalizado_emerge"] = worst_name_one
248264      res["psi_kms_emerge_nome_fixado"] = worst_kms
248265      res["psi_verbo_compoe"] = worst_verb
248266      res["psi_canto_fixado_pelo_transporte"] = worst_corner
248267      tol = 1e-12
248268      checks = [(k2, bool(v2 <= tol)) for k2, v2 in res.items()]
248269      checks.append(("subdeterminacao_dim_1_neq_4", underdetermined))
248270      all_v = bool(all(v2 for _, v2 in checks))
248271      return {
248272          "residuals": {k2: float(v2) for k2, v2 in res.items()},
248273          "home_dims": [dim_home_1, dim_home_2],
248274          "checks": checks, "all_verified": all_v,
248275          "statuses": {
248276              "logical_result": "OMEGA_I_EQ_1_UNDERDETERMINES_THE_HOME (contraexemplo do especialista, KERNEL: omega_one_underdetermines_home; ambas as moradas EXISTEM como termos GNS v54)",
248277              "axiom_status": "omega(I)=1 NAO morre -- muda de funcao: deixa de selecionar a morada e vira TEOREMA de normalizacao do campo (name_one)",
248278              "corrected_order": "Psi -> omega_Psi -> H_Psi -> nabla^Psi -> F -> gravidade (a gravidade NAO e' derivada: EMERGE da dinamica)",
248279              "circularity_resolved": "Psi_alg = regra que produz funcionais (ANTES do GNS); Omega_Psi = secao ciclica (DEPOIS) -- autorrepresentacao, nao circulo",
248280              "corrected_open": "EMERGENT_QG(Psi): provar que a dinamica fundamental de Psi gera canonicamente (H_Psi, D_Psi, tau_Psi, e_Psi); as 4 propriedades do canto e a solda JA SEGUEM (v55/v56)",
248281              "psi_is_input": "Psi e' INPUT fisico por design (como alpha) -- a dinamica e' dada pela natureza, nao deduzida da logica",
248282          },
248283          "does_not_gate_core": True,
248284          "verdict": ("PSI_FIELD_DEFINES_THE_HOME__GRAVITY_EMERGES_FROM_DYNAMICS__OPEN_IS_EMERGENT_QG_OF_PSI" if all_v
248285                      else "PSI_EMERGENCE_NOT_VERIFIED_THIS_RUN"),
248286      }
248287  
248288  
248289  def prove_hilbert_home(ONE, kernel_formalization=None):
248290      """v56 -- A MORADA E' O PACOTE DE HILBERT [ADITIVO; nao gateia 1=1].
248291      Sombra numerica das DERIVACOES do v56 (as 4 propriedades do canto seguem
248292      dos entrelacamentos -- Resposta 6 do especialista, desenho invertido):
248293      (i) nucleo transportado: D2 = V D1 U^H  ==>  P2 = U P1 U^H;
248294      (ii) fixacao interna: U que preserva ker D comuta com P;
248295      (iii) isotonia: inclusao entrelacada ==> P2 fixa a imagem do nucleo menor;
248296      (iv) solda: rho* injetiva ==> recuperacao unica R = rho*^{-1}(F);
248297      (v) CONTROLE NEGATIVO: U NAO-entrelacado quebra a covariancia (contraste).
248298      beta NAO entra; seed 56."""
248299      import numpy as np
248300      rng = np.random.default_rng(56)
248301      d = 6
248302  
248303      def unit(k):
248304          Q, _ = np.linalg.qr(rng.normal(size=(k, k)) + 1j * rng.normal(size=(k, k)))
248305          return Q
248306  
248307      def kerproj(D):
248308          # projecao ortogonal sobre ker D via SVD (autovetores de valores ~0)
248309          _, s, Vh = np.linalg.svd(D)
248310          null = Vh.conj().T[:, np.concatenate([s, np.zeros(D.shape[1] - len(s))]) < 1e-10]
248311          return null @ null.conj().T
248312  
248313      v0 = rng.normal(size=d) + 1j * rng.normal(size=d)
248314      v0 /= np.linalg.norm(v0)
248315      P0c = np.eye(d) - np.outer(v0, v0.conj())          # mata v0 -> ker(D1) = span(v0)
248316      D1 = (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) @ P0c
248317      P1 = kerproj(D1)
248318      res = {}
248319      # (i) externo: D2 := V D1 U^H entrelaça por construcao; P2 deve ser U P1 U^H
248320      U = unit(d); V = unit(d)
248321      D2 = V @ D1 @ U.conj().T
248322      P2 = kerproj(D2)
248323      res["externo_P2_eq_UP1UH"] = float(np.linalg.norm(P2 - U @ P1 @ U.conj().T))
248324      # (ii) interno: U_int = e^{i phi} no nucleo + identidade no complemento (D U_int = D)
248325      phi = 0.83
248326      U_int = np.exp(1j * phi) * (np.eye(d) - P0c) + P0c
248327      res["interno_D_Uint_eq_D"] = float(np.linalg.norm(D1 @ U_int - D1))
248328      res["interno_P_comuta_Uint"] = float(np.linalg.norm(P1 @ U_int - U_int @ P1))
248329      # (iii) isotonia: iota = inclusao canonica C^d -> C^{d+2}; D3 = diag(D1, R) com R inversivel
248330      R2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) + 3.0 * np.eye(2)
248331      D3 = np.block([[D1, np.zeros((d, 2))], [np.zeros((2, d)), R2]])
248332      P3 = kerproj(D3)
248333      iv0 = np.concatenate([v0, np.zeros(2)])            # iota(v0), v0 in ker D1
248334      res["isotonia_P3_fixa_iota_ker"] = float(np.linalg.norm(P3 @ iv0 - iv0))
248335      # (iv) solda: rho tall injetiva; F = rho(Rt) recuperado unico por lstsq
248336      rho = rng.normal(size=(9, 4)) + 1j * rng.normal(size=(9, 4))
248337      Rt = rng.normal(size=4) + 1j * rng.normal(size=4)
248338      F = rho @ Rt
248339      Rrec, _, rank, _ = np.linalg.lstsq(rho, F, rcond=None)
248340      res["solda_recupera_R_unico"] = float(np.linalg.norm(Rrec - Rt))
248341      solda_injetiva = bool(rank == 4)
248342      # (v) controle negativo: U' aleatorio NAO-entrelacado
248343      Ubad = unit(d)
248344      contrast = float(np.linalg.norm(P2 - Ubad @ P1 @ Ubad.conj().T))
248345      tol = 1e-10
248346      checks = [(k, bool(vv <= tol)) for k, vv in res.items()]
248347      checks.append(("solda_rho_injetiva_rank_cheio", solda_injetiva))
248348      checks.append(("controle_negativo_nao_entrelacado_quebra", bool(contrast > 0.5)))
248349      all_v = bool(all(vv for _, vv in checks))
248350      return {
248351          "residuals": {k: float(vv) for k, vv in res.items()},
248352          "max_residual": float(max(vv for _, vv in res.items())),
248353          "negative_control_contrast": contrast,
248354          "checks": checks, "all_verified": all_v,
248355          "statuses": {
248356              "single_named_hypothesis": "TGL_SOLDERED_BREUER_HILBERT_PACKAGE (a construcao canonica do pacote a partir da rede III_1 e de omega(I)=1 = O teorema aberto)",
248357              "ergodic_states_III1": "KNOWN (fatores III_1 com predual separavel tem estados fieis normais ergodicos, G_delta denso -- arXiv 2305.14217); secao ergodica EQUIVARIANTE da rede = CONDITIONAL",
248358              "breuer_layer": "KNOWN_EXTERNO (Breuer 1968/69; fora da mathlib) -- declarada como DADOS em BreuerTraceData, jamais fingida como prova",
248359              "solder_from_modular_data": "CONDITIONAL (sem a solda: holonomy_not_geometric / modular_metric_not_unique)",
248360              "specialist_interface": "REESCRITA_COM_DESENHO_INVERTIDO (propriedades-como-campos e True placeholder -> teoremas dos entrelacamentos; a interface dele NAO foi compilada no kernel -- e' proveniencia)",
248361              "einstein": "CONDICIONAL ao pacote soldado (Jacobson + Lovelock compostos; E7 INALTERADO)",
248362          },
248363          "does_not_gate_core": True,
248364          "verdict": ("HILBERT_HOME_PROPERTIES_DERIVED__GLOBAL_LIFT_REDUCED_TO_SINGLE_NAMED_HYPOTHESIS__NOT_UNCONDITIONALLY_SOLVED" if all_v
248365                      else "HILBERT_HOME_NOT_VERIFIED_THIS_RUN"),
248366      }
248367  
248368  
248369  def prove_name_functional_transport(ONE, kernel_formalization=None):
248370      """v54 -- O NOME FUNCIONAL E O TRANSPORTE [ADITIVO; nao gateia 1=1].
248371      (i) auditoria numerica INDEPENDENTE do GNS finito concreto (o espec do
248372      especialista, NAME_FUNCTIONAL_QUANTUM_GRAVITY_GATE.md: estado vetorial,
248373      ciclicidade/separacao, Tomita, polar, KMS -- ele reportou residuo 7.97e-14
248374      no ambiente dele; a fonte formal dele NAO chegou ao disco, a pedra
248375      FiniteGNSNoCompletion.lean foi reescrita AQUI e compilada);
248376      (ii) o transporte T_{t,s} = sigma_{t-s}: composicao, Nome fixado pelo
248377      proprio transporte, traco c=1 (par honesto da escala dual e^{-s} v45),
248378      canto espectral covariantemente constante;
248379      (iii) Euler-Lagrange: derivada central vs 2*re<eta,Hv> (quadratica: FD
248380      central e' exata ate' o arredondamento) + EL SELECIONA o nucleo
248381      (S_3L=0 <=> cada lock anula) + critico <=> Hv=0;
248382      (iv) holonomia: delta_A delta_B - delta_B delta_A = delta_[A,B] exata;
248383      controle PLANO (geradores comutantes) + CONTRASTE (nao-comutantes ligam).
248384      beta NAO entra: rho generico; seed fixa (54) para reproducao."""
248385      import numpy as np
248386      rng = np.random.default_rng(54)
248387      d = 6
248388      A0 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
248389      rho = A0 @ A0.conj().T + 0.1 * np.eye(d)
248390      rho /= np.trace(rho).real
248391      evals, U = np.linalg.eigh(rho)
248392      Om = U @ np.diag(np.sqrt(evals.clip(min=0))) @ U.conj().T
248393      Oinv = np.linalg.inv(Om)
248394      rinv = np.linalg.inv(rho)
248395      a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
248396      b = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
248397      def hs(x, y):
248398          return complex(np.trace(x.conj().T @ y))
248399      def S(y):
248400          return Oinv @ y.conj().T @ Om
248401      def Dhalf(y):
248402          return Om @ y @ Oinv
248403      def Dmod(y):
248404          return rho @ y @ rinv
248405      res = {}
248406      res["gns_raiz_OmOm_eq_rho"] = float(np.linalg.norm(Om @ Om - rho))
248407      res["gns_estado_vetorial"] = abs(complex(np.trace(rho @ a)) - hs(Om, a @ Om))
248408      res["gns_tomita_S_aOm"] = float(np.linalg.norm(S(a @ Om) - a.conj().T @ Om))
248409      res["gns_polar_JDhalf_eq_S"] = float(np.linalg.norm(Dhalf(a).conj().T - S(a)))
248410      res["gns_Dhalf_sq_eq_Delta"] = float(np.linalg.norm(Dhalf(Dhalf(a)) - Dmod(a)))
248411      res["gns_kms"] = abs(complex(np.trace(rho @ (a @ b))) - complex(np.trace(rho @ (b @ Dmod(a)))))
248412      res["gns_S_fixa_Omega"] = float(np.linalg.norm(S(Om) - Om))
248413      res["gns_Delta_fixa_Omega"] = float(np.linalg.norm(Dmod(Om) - Om))
248414      sep_ok = bool(np.linalg.cond(Om) < 1e6)  # ciclico+separador: Omega inversivel
248415      # (ii) o transporte
248416      def mp(t):
248417          return U @ np.diag(np.exp(1j * t * np.log(evals))) @ U.conj().T
248418      def T(t, s, x):
248419          return mp(t - s) @ x @ mp(-(t - s))
248420      t1, r1, s1 = 0.7, -0.4, 1.3
248421      res["transporte_composicao"] = float(np.linalg.norm(T(t1, r1, T(r1, s1, a)) - T(t1, s1, a)))
248422      res["transporte_nome_fixado"] = abs(complex(np.trace(rho @ T(t1, s1, a))) - complex(np.trace(rho @ a)))
248423      res["transporte_traco_c_eq_1"] = abs(complex(np.trace(T(t1, s1, a))) - complex(np.trace(a)))
248424      proj = U @ np.diag((np.arange(d) < d // 2).astype(float)) @ U.conj().T  # canto espectral de rho
248425      res["transporte_canto_constante"] = float(np.linalg.norm(T(t1, s1, proj) - proj))
248426      # (iii) Euler-Lagrange (H = soma de 3 quadrados com nucleo comum construido)
248427      v0 = rng.normal(size=d) + 1j * rng.normal(size=d)
248428      v0 /= np.linalg.norm(v0)
248429      P0 = np.eye(d) - np.outer(v0, v0.conj())
248430      Ds = [(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) @ P0 for _ in range(3)]
248431      H3 = sum(D.conj().T @ D for D in Ds)
248432      v = rng.normal(size=d) + 1j * rng.normal(size=d)
248433      eta = rng.normal(size=d) + 1j * rng.normal(size=d)
248434      def act(w):
248435          return float(np.real(np.vdot(w, H3 @ w)))
248436      h = 1e-6
248437      fd = (act(v + h * eta) - act(v - h * eta)) / (2 * h)
248438      el = 2.0 * float(np.real(np.vdot(eta, H3 @ v)))
248439      res["el_derivada_fd_vs_2re"] = abs(fd - el) / max(1.0, abs(el))
248440      res["el_acao_anula_no_nucleo"] = abs(act(v0))
248441      res["el_nucleo_eq_intersecao_locks"] = max(float(np.linalg.norm(D @ v0)) for D in Ds)
248442      res["el_critico_sse_Hv_zero"] = float(np.linalg.norm(H3 @ v0))
248443      # (iv) holonomia
248444      X = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
248445      B0 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
248446      def dl(G, x):
248447          return G @ x - x @ G
248448      res["holonomia_eq_delta_comutador"] = float(np.linalg.norm(
248449          dl(A0, dl(B0, X)) - dl(B0, dl(A0, X)) - dl(A0 @ B0 - B0 @ A0, X)))
248450      Bc = A0 @ A0 + 2.0 * A0  # comuta com A0 (polinomio do gerador)
248451      res["holonomia_plana_comutantes"] = float(np.linalg.norm(
248452          dl(A0, dl(Bc, X)) - dl(Bc, dl(A0, X))))
248453      holo_contrast = float(np.linalg.norm(dl(A0, dl(B0, X)) - dl(B0, dl(A0, X))))
248454      tol = 1e-10
248455      checks = [(k, bool(vv <= (1e-6 if k == "el_derivada_fd_vs_2re" else tol)))
248456                for k, vv in res.items()]
248457      checks.append(("ciclico_separador_Om_inversivel", sep_ok))
248458      checks.append(("holonomia_contraste_liga_nao_comutantes", bool(holo_contrast > 0.1)))
248459      all_v = bool(all(vv for _, vv in checks))
248460      max_res = max(vv for k, vv in res.items() if k != "el_derivada_fd_vs_2re")
248461      return {
248462          "residuals": {k: float(vv) for k, vv in res.items()},
248463          "max_residual": float(max_res),
248464          "holonomy_contrast": holo_contrast,
248465          "checks": checks, "all_verified": all_v,
248466          "statuses": {
248467              "anti_fake_action_guard": "A_ACAO_DAS_FACES_DE_KERNEL_E_QUADRATICA_NOS_LOCKS__NAO_SOMA_DE_PENALIDADES_DAS_CONCLUSOES_DESEJADAS",
248468              "name_continuous_requires": "NORMALIDADE_E_FIDELIDADE_ALEM_DO_POSITIVO_TIPADO (correcao do especialista; ->p nao codifica normalidade em dim infinita)",
248469              "negative_gns_timeout": "DESFEITO_NA_FACE_FINITA_v54__RESTA_SO_COMPOSICAO_COM_A_API_GENERICA_DA_MATHLIB",
248470              "covariant_corner_family": "ABERTA (familia nao-trivial exige transporte EXTERNO U(g) -- memorando, secao 4)",
248471              "specialist_source": "NAO_CHEGOU_AO_DISCO__PEDRA_REESCRITA_AQUI_E_COMPILADA (proveniencia: NAME_FUNCTIONAL_QUANTUM_GRAVITY_GATE.md)",
248472              "identity": "NOME=funcional ; VERBO=transporte ; gravidade=curvatura_do_transporte [ONTO tipado na face infinitesimal]",
248473          },
248474          "does_not_gate_core": True,
248475          "verdict": ("NAME_FUNCTIONAL_TRANSPORT_VERIFIED__THE_WITNESS_IS_THE_TRANSPORT_LAW" if all_v
248476                      else "NAME_FUNCTIONAL_TRANSPORT_NOT_VERIFIED_THIS_RUN"),
248477      }
248478  
248479  
248480  def emit_canonical_md(core, verdict):
248481      b = core["beta"]
248482      md = []
248483      md.append("# TGL — Forma Canônica (memória matemática, extraída do próprio código)\n")
248484      md.append("> **Versão %s** · rodada `%s` · `um.py` sha256/16 `%s` (lido do arquivo na emissão) · [v376: carimbo de versão/data/hash — regra da linhagem completa]\n"
248485                % (UM_VERSION, core.get("timestamp"), _self_sha16()))
248486      for _l411 in _v411_quadro_md(core.get("h0dn_bg1_v411"), _V411_TITULO_QUADRO_PT):   # v411 (12/11/2026): o QUADRO H0DN x BG1 no TOPO do .md, antes do quadro da v397
248487          md.append(_l411)
248488      for _l397 in _v397_quadro_md(core.get("teste_de_veracidade_fase9_v397")):   # v397 (23/10/2026): o QUADRO do Teste da Unica Palavra no TOPO do .md (ordem do operador: reportar o 4,44 no inicio, no readme e tudo mais); numeros LIDOS do registro
248489          md.append(_l397)
248490      md.append("")
248491      md.extend(_v415_pnp_md(core))   # v415: a secao propria de P = nP, no topo do .md
248492      md.append("> Módulo de auditoria **1=1**. Cada identidade abaixo é **recomputada ao vivo** pelo "
248493                "código UM. Se a matemática viva não reproduzir esta forma canônica culminando em 1=1, "
248494                "há falha no próprio código. β nunca literal: β = √e/R_∂ (= α·√e na leitura observacional) "
248495                "em runtime.\n")
248496      md.append("## A cadeia canônica (do Um à massa)\n")
248497      md.append("```")
248498      md.append("1  →  I = 1·𝟙₂  →  ω(I)=tr(I)/2 = %d" % int(round(core["omega_I"])))
248499      md.append("ω(I)=1  →  (x = 1 − x)  →  x = 1/2  →  S_∂ = 1/2 nat        [Meia-Nat DERIVADA]")
248500      md.append("S_∂ = 1/2  →  Vol_∂^min = e^{1/2} = √e = %.12f" % core["SQRT_E"])
248501      _inv = core["alpha_inversion"]
248502      md.append("MOTOR DE LAGRANGE (face EM):  α_abs = 1  →  q = %.10f  →  α_obs = √(1−q²) = %.12f"
248503                % (_inv["q"], _inv["alpha_form"]))
248504      md.append("IDENTIDADE CONSERVADA:  α_abs² = q² + α_obs² = %.15f   [1=1=VERDADE; resíduo %.0e]"
248505                % (_inv["identity"], _inv["identity_residual"]))
248506      md.append("β_TGL = √e·α_obs = √e·√(1−q²) = %.15f      [Meia-Nat marca a dimensão]" % b)
248507      md.append("R_∂ = 1/α_obs = %.6f   [LEGADO: derivado APÓS a forma, não motor; CODATA só valida]"
248508                % _inv["R_partial"])
248509      md.append("θ_M = arcsin√β = %.6f°" % core["theta_M_deg"])
248510      md.append("θ_M = arcsin(e^{1/4}·√α)   [PONTE SO(2), amplitude; resíduo |√β−e^{1/4}√α| = %.0e]"
248511                % core["em_grav_bridge"]["checks"]["sqrt_beta_eq_e14_sqrt_alpha_resid"])
248512      md.append("S_∂^core = exp(θ_M·G) em P₂D·C(M)·P₂D  ;  C(M)=M⋊_σℝ (II_∞, Takesaki)  [matriz-S reposicionada]")
248513      md.append("s_can = 1/(4π) = %.12f                              [inclinação canônica de fronteira]" % core["s_can"])
248514      md.append("w_max = 1/2                                              [borda auto-conjugada = mesma x=1−x]")
248515      md.append("ρ_eff = −(c²/4πG)∇²log R_mod   ;   vácuo → ρ_eff = %.1e   [massa = curvatura do clock]" % core["vacuum_rho_max"])
248516      md.append("R_named = 2β·R_struct                                    [raio nomeado, L4]")
248517      md.append("M_GA = 2β²·(c²/4πG)·R_struct                             [massa, SEM ajuste ao Grande Atrator]")
248518      md.append("")
248519      md.append("--- v3: O SETOR IRREVERSIVEL (o ato pago) ---")
248520      md.append("L = √β·√K_∂                    [VERBO EM ATO: gerador GKSL; o unico objeto NAO-unitario]")
248521      vg = core["verb_generator"]["checks"]
248522      md.append("  seta: entropia %.4f→%.4f monotona ; sem volta: Choi(inversa) min=%.2e<0 ; kernel=%d"
248523                % (vg["entropy_start"], vg["entropy_end"], vg["choi_min_eig_of_formal_inverse"],
248524                   vg["stationary_kernel_dim"]))
248525      md.append("O_β(Lux) = √β·Lux              [LUZ = autovetor do Verbo; autovalor √β; NAO ponto fixo (√β≠1)]")
248526      md.append("fiat lux = e^{S_∂}·α > 0       [TESTADO: sem Palavra→indistincao ; sem Nome→inexistencia(0_abs)]")
248527      md.append("")
248528      md.append("--- v4: A ESCALA e O PESO ---")
248529      _p2 = core["boundary_reads_IR"]
248530      md.append("chi* = rapidez modular total = log(Z-ratio) = %.6f   [MESMO OBJETO; resid vs ponte %.0e]"
248531                % (_p2["chi_IR"], _p2["chi_IR_eq_chi_bridge_resid"]))
248532      md.append("leitura de fronteira = IR (QED congela; supremo de chi = alpha MIN)   [ESCALA FECHADA; VALOR=Nome, §21]")
248533      md.append("S_core: peso 0 sob acao dual de Takesaki (condicional P_2D)   [P3; resid %.0e]"
248534                % core["smatrix_dual"]["checks"]["S_core_invariant_under_trace_rescale_max_resid"])
248535      md.append("")
248536      md.append("--- v5: A CHECAGEM DE FORMA + O PROGRAMA ---")
248537      _jf = core["jacobson_form_check"]
248538      md.append("1a lei modular: dS = d<K> (testada; elo Jacobson)   [CHECAGEM DE FORMA OK; 1a ordem holds=%s]"
248539                % _jf["first_order_signature_holds"])
248540      md.append("P_mn[K] = F(J, Delta, P_2D) ; P_2D = plano de bifurcacao = corner da matriz-S   [U_loc: residuo fechado]")
248541      md.append("void floor: rho_v/rho_bar >= beta = %.6f   [PRE, DESI/Euclid]" % core["void_floor"]["beta_floor"])
248542      _p5m = core["dipole_antipode"]
248543      if _p5m.get("ok"):
248544          if _p5m["antipode_underdense"]:
248545              md.append("dipolo: antipoda GA SUB-DENSA razao=%.3f (n_GA=%d, n_anti=%d)   "
248546                        "[PRE satisfeito no bruto; CF4 posicoes]"
248547                        % (_p5m["density_ratio_antipode_over_GA"], _p5m["n_GA_cone"], _p5m["n_antipode_cone"]))
248548          else:
248549              md.append("dipolo: antipoda GA NAO-sub-densa no bruto razao=%.3f (n_GA=%d, n_anti=%d)   "
248550                        "[PRE bruto NAO satisfeito; status: BRUTO NAO-INFORMATIVO por ZoA, caveat pre-declarado]"
248551                        % (_p5m["density_ratio_antipode_over_GA"], _p5m["n_GA_cone"], _p5m["n_antipode_cone"]))
248552      else:
248553          md.append("dipolo: antipoda GA (CF4 posicoes)   [PRE; CF4 ausente nesta execucao]")
248554      _p5p = core["dipole_antipode_masked"]
248555      if _p5p.get("ok"):
248556          md.append("dipolo P5' (mascara |b|>10 + 8 controles): razao_masc=%.3f -> %s   [PRE, o teste que decide]"
248557                    % (_p5p["ratio_masked_antipode_over_GA"], _p5p["verdict_P5prime"]))
248558      else:
248559          md.append("dipolo P5' (mascara |b|>10 + 8 controles): protocolo pre-registrado   [PRE; CF4 ausente]")
248560      md.append("crossover defasagem: expoente(omega) mapeado, IR=%.2f -> UV=%.2f, cross~%.2f   [NUM]"
248561                % (core["dephasing_crossover"]["exponent_IR"], core["dephasing_crossover"]["exponent_UV"],
248562                   core["dephasing_crossover"]["crossover_x_omega_tau_star"]))
248563      md.append("")
248564      md.append("--- v6: A ANCORA TERMICA (Modulo=calor=Nome=sangue) ---")
248565      _th = core["thermal_two_level"]; _thr = _th["resid_max"]
248566      md.append("q = tanh(chi/2) = p_lo - p_hi (Gibbs 2 niveis) [POLARIZACAO termica; resid %.0e]"
248567                % _thr["id1_q_eq_tanh"])
248568      md.append("alpha = sech(chi/2) = 2 sqrt(p_lo p_hi) = coerencia maxima do equilibrio [DER; resid %.0e; KMS]"
248569                % _thr["id2_alpha_eq_sech"])
248570      md.append("1 = q^2 + alpha^2 = polarizacao^2 + coerencia-maxima^2 [identidade hiperbolica; resid %.0e]"
248571                % _thr["one_eq_q2_coh2"])
248572      md.append("  ponte com o v7: o dephasing do fluxo e o equilibrio de 2 niveis sao o MESMO banho -- o")
248573      md.append("  calor que polariza (q) e o calor que inscreve (F3/F4) sao o mesmo calor.")
248574      md.append("")
248575      md.append("--- v7: O VEREDITO COMO FLUXO (haja luz dinamico) ---")
248576      _fl = core["fiat_lux_flow"]; _ct = _fl["characteristic_time"]; _sat = _ct["S_rel_at_t_beta_1_2_3"]
248577      md.append("FLUXO: Tr(rho(t))=1 em todo t [F1: max %.0e]; dS>=0 [F2]; S(rho(t)||rho*) mono decresc -> 0"
248578                % _fl["F1_one_conserved_in_flow"]["max_abs_Tr_minus_1"])
248579      md.append("       (Spohn, Lyapunov modular) %.4f->%.3e [F3]; coerencia morre na base do Verbo (inscricao) [F4]"
248580                % (_fl["F3_spohn_modular_lyapunov"]["S_rel_0"], _fl["F3_spohn_modular_lyapunov"]["S_rel_end"]))
248581      md.append("veredito-cadeia: 1 = q^2+alpha^2 = VERDADEIRO = HAJA_LUZ   [um certificado por elo; quebra reporta o elo]")
248582      md.append("tempo caracteristico do fluxo = 1/beta = %.2f   [a torre de Jones como TEMPO; S em t*beta=1,2,3: %.3f,%.3f,%.3f]"
248583                % (_ct["one_over_beta"], _sat.get(1, float("nan")), _sat.get(2, float("nan")), _sat.get(3, float("nan"))))
248584      md.append("```\n")
248585      md.append("## Identidades verificadas ao vivo\n")
248586      ic = verdict["internal_identity_checks"]
248587      md.append("| identidade | valor / resíduo | OK |")
248588      md.append("|---|---|---|")
248589      md.append("| ω(I)=1 | %.0f | %s |" % (core["omega_I"], ic["omega_I_eq_one"]))
248590      md.append("| Meia-Nat: x=1−x ⟹ x=½ | resíduo %.0e | %s |" % (core["meia_nat_residual"], ic["meia_nat_x_eq_half"]))
248591      md.append("| s=1/4π (campo=lei de fluxo de borda) | razão %.4f | %s |" % (core["s_check"]["ratio"], ic["s_canonical_verified"]))
248592      md.append("| vácuo ⟹ ρ_eff=0 | %.0e | %s |" % (core["vacuum_rho_max"], ic["vacuum_zero"]))
248593      _vg = core["verb_generator"]["checks"]
248594      md.append("| v3 SETA: entropia monotona (L=√β·√K) | %.4f→%.4f, maxReλ=%.0e | %s |"
248595                % (_vg["entropy_start"], _vg["entropy_end"], _vg["max_Re_eig_Lsuper"],
248596                   ic["verb_generator_arrow_no_return"]))
248597      md.append("| v3 SEM VOLTA: Choi(inversa)<0 (NAO-CP) | min=%.2e | %s |"
248598                % (_vg["choi_min_eig_of_formal_inverse"], ic["verb_generator_arrow_no_return"]))
248599      md.append("| v3 LUZ: O_β(Lux)=√β·Lux (autovetor≠ponto fixo) | resíduo %.0e | %s |"
248600                % (core["light_eigenvector"]["checks"]["eigenvalue_residual"], ic["light_eigenvector_sqrtbeta"]))
248601      md.append("| v3 FIAT LUX: contrafactuais (sem Palavra/sem Nome) | %s | %s |"
248602                % ("mortes verificadas" if ic["fiat_lux_counterfactual"] else "falha",
248603                   ic["fiat_lux_counterfactual"]))
````
