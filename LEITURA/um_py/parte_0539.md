<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 539 de 542 · reading edition, part 539 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 487.653 a 488.226 do um.py; bytes [83835175, 83910966) da fonte (o original exato desta faixa: `curl -L -r 83835175-83910965 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0538.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0540.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0539.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
487653          print("H0DN x BG1 ABERTO [v411 -- D169, a ordem do operador de 12/11/2026, citada por data e sha16 48612e7f3c9004f2, nao transcrita: o teste da razao de Hubble local/fundo, aberto uma vez depois do commit publico do pre-registro, RECALCULADO neste rito a partir dos bytes embutidos; o primario sob o modelo de erros publicado e, ao lado, as Cefeidas livres; retrodicao sem ajuste, emenda posterior a guarda, teste nao cego; provado e' validade, nao creditacao; o gate nao se move]")
487654          print("  primario (modelo publicado): Z nulo = %s ; Z K = %s ; ramo %s  ||  Cefeidas livres (ao lado, no mesmo item): Z nulo = %s ; Z K = %s ; ramo %s  ||  checagens ok = %s/%s ; gate = %s" % (_p411.get("z_null"), _p411.get("z_tgl"), _p411.get("ramo"), _c411.get("z_null"), _c411.get("z_tgl"), _c411.get("ramo"), sum(1 for c_ in _h411m if c_.get("ok")), len(_h411m) or None, "o mesmo da base" if any(c_.get("id") == "c14" and c_.get("ok") for c_ in _h411m) else "DIFERENTE OU NAO LIDO"))
487655          print("  >>> %s <<<\n" % _h411["verdict"])
487656          _n411 = _v411_rodar_specs(core)
487657          print("   [v411] o registro com funcao e os por spec da v411: %s | specs: %d (selados %d)" % (" | ".join("%s=%s" % (k_, "SELOU" if (core.get(k_) or {}).get("all_verified") is True else "NAO") for k_ in _V411_REGISTROS_FUNCAO), len(_n411), sum(1 for k_ in _n411 if (core.get(k_) or {}).get("all_verified") is True)))
487658      except Exception as _e411:
487659          print("   [v411] AVISO: o registro do H0DN v411 ou os registros por spec da v411 nao rodaram: %r" % (_e411,))
487660      try:   # v412: os cinco registros por especificacao (a camada cientifica, o leitor da formula, a matematica que restava, a parede do teste cego e as definicoes da teoria); excecao vira AVISO visivel, nunca derruba o rito
487661          _n412 = _v412_rodar_specs(core)
487662          print("   [v412] registros por spec: %s | selados %d de %d" % (" | ".join("%s=%s" % (k_, "SELOU" if (core.get(k_) or {}).get("all_verified") is True else "NAO") for k_ in _n412), sum(1 for k_ in _n412 if (core.get(k_) or {}).get("all_verified") is True), len(_n412)))
487663          for _k412 in _n412:
487664              print("  >>> %s <<<" % (core.get(_k412) or {}).get("verdict"))
487665      except Exception as _e412:
487666          print("   [v412] AVISO: os registros por spec da v412 nao rodaram: %r" % (_e412,))
487667      try:   # v413: os seis registros por especificacao (a ponte de Cook-Levin, a fronteira dos tres literais, o operador de consciencia, a identidade preservada, a cobertura do relatorio de axiomas e as definicoes da teoria); excecao vira AVISO visivel, nunca derruba o rito
487668          _n413 = _v413_rodar_specs(core)
487669          print("   [v413] registros por spec: %s | selados %d de %d" % (" | ".join("%s=%s" % (k_, "SELOU" if (core.get(k_) or {}).get("all_verified") is True else "NAO") for k_ in _n413), sum(1 for k_ in _n413 if (core.get(k_) or {}).get("all_verified") is True), len(_n413)))
487670          for _k413 in _n413:
487671              print("  >>> %s <<<" % (core.get(_k413) or {}).get("verdict"))
487672      except Exception as _e413:
487673          print("   [v413] AVISO: os registros por spec da v413 nao rodaram: %r" % (_e413,))
487674      try:   # v414: os quatro registros por especificacao
487675          _n414 = _v414_rodar_specs(core)
487676          print("   [v414] registros por spec: %s | selados %d de %d" % (" | ".join("%s=%s" % (k_, "SELOU" if (core.get(k_) or {}).get("all_verified") is True else "NAO") for k_ in _n414), sum(1 for k_ in _n414 if (core.get(k_) or {}).get("all_verified") is True), len(_n414)))
487677      except Exception as _e414:
487678          print("   [v414] AVISO: os registros por spec da v414 nao rodaram: %r" % (_e414,))
487679      try:   # v415: os registros por especificacao
487680          _n415 = _v415_rodar_specs(core)
487681          print("   [v415] registros por spec: %s | selados %d de %d" % (" | ".join("%s=%s" % (k_, "SELOU" if (core.get(k_) or {}).get("all_verified") is True else "NAO") for k_ in _n415), sum(1 for k_ in _n415 if (core.get(k_) or {}).get("all_verified") is True), len(_n415)))
487682      except Exception as _e415:
487683          print("   [v415] AVISO: os registros por spec da v415 nao rodaram: %r" % (_e415,))
487684      try:   # v416: os registros por especificacao
487685          _n416 = _v416_rodar_specs(core)
487686          print("   [v416] registros por spec: %s | selados %d de %d" % (" | ".join("%s=%s" % (k_, "SELOU" if (core.get(k_) or {}).get("all_verified") is True else "NAO") for k_ in _n416), sum(1 for k_ in _n416 if (core.get(k_) or {}).get("all_verified") is True), len(_n416)))
487687      except Exception as _e416:
487688          print("   [v416] AVISO: os registros por spec da v416 nao rodaram: %r" % (_e416,))
487689      try:   # v417: os registros por especificacao
487690          _n417 = _v417_rodar_specs(core)
487691          print("   [v417] registros por spec: %s | selados %d de %d" % (" | ".join("%s=%s" % (k_, "SELOU" if (core.get(k_) or {}).get("all_verified") is True else "NAO") for k_ in _n417), sum(1 for k_ in _n417 if (core.get(k_) or {}).get("all_verified") is True), len(_n417)))
487692      except Exception as _e417:
487693          print("   [v417] AVISO: os registros por spec da v417 nao rodaram: %r" % (_e417,))
487694      try:   # v418: os registros por especificacao
487695          _n418 = _v418_rodar_specs(core)
487696          print("   [v418] registros por spec: %s | selados %d de %d" % (" | ".join("%s=%s" % (k_, "SELOU" if (core.get(k_) or {}).get("all_verified") is True else "NAO") for k_ in _n418), sum(1 for k_ in _n418 if (core.get(k_) or {}).get("all_verified") is True), len(_n418)))
487697      except Exception as _e418:
487698          print("   [v418] AVISO: os registros por spec da v418 nao rodaram: %r" % (_e418,))
487699      try:   # v419: os registros por especificacao
487700          _n419 = _v419_rodar_specs(core)
487701          print("   [v419] registros por spec: %s | selados %d de %d" % (" | ".join("%s=%s" % (k_, "SELOU" if (core.get(k_) or {}).get("all_verified") is True else "NAO") for k_ in _n419), sum(1 for k_ in _n419 if (core.get(k_) or {}).get("all_verified") is True), len(_n419)))
487702      except Exception as _e419:
487703          print("   [v419] AVISO: os registros por spec da v419 nao rodaram: %r" % (_e419,))
487704      try:   # v420: os registros por especificacao
487705          _n420 = _v420_rodar_specs(core)
487706          print("   [v420] registros por spec: %s | selados %d de %d" % (" | ".join("%s=%s" % (k_, "SELOU" if (core.get(k_) or {}).get("all_verified") is True else "NAO") for k_ in _n420), sum(1 for k_ in _n420 if (core.get(k_) or {}).get("all_verified") is True), len(_n420)))
487707      except Exception as _e420:
487708          print("   [v420] AVISO: os registros por spec da v420 nao rodaram: %r" % (_e420,))
487709      try:   # v421: os registros por especificacao
487710          _n421 = _v421_rodar_specs(core)
487711          print("   [v421] registros por spec: %s | selados %d de %d" % (" | ".join("%s=%s" % (k_, "SELOU" if (core.get(k_) or {}).get("all_verified") is True else "NAO") for k_ in _n421), sum(1 for k_ in _n421 if (core.get(k_) or {}).get("all_verified") is True), len(_n421)))
487712      except Exception as _e421:
487713          print("   [v421] AVISO: os registros por spec da v421 nao rodaram: %r" % (_e421,))
487714      try:   # v415: the final proof of the single gate, read after the H0DN x BG1 register and every spec register; an exception becomes a visible warning and the gate stays at the four degrees
487715          _pf415 = _v415_final_proof(core)
487716          _pn415, _pc415 = _pf415.get("nature") or {}, _pf415.get("computation") or {}
487717          print("PROVA FINAL [v415 -- o gate unico]: natureza (H0DN x BG1 a %s sigma; minimo %s) = %s ; computacao (a maquina com o leitor, termo no kernel; %d pinado(s)) = %s ; checagens = %s"
487718                % (_pn415.get("n_sigma"), _pn415.get("min_sigma"), _pn415.get("flag"), len(_pc415.get("terms_pinned") or []), _pc415.get("flag"), _pf415.get("all_verified")))
487719          print("  a maquina sem o leitor (%s) = %s" % (((_pc415.get("bare_machine") or {}).get("target")), ((_pc415.get("bare_machine") or {}).get("status"))))
487720          print("  gate dos quatro degraus = %s" % _pf415.get("verdict_four_degrees"))
487721          print("  gate = %s" % (((core.get("qg_closure") or {}).get("gate") or {}).get("verdict")))
487722          print("  >>> %s <<<\n" % _pf415.get("verdict"))
487723      except Exception as _e415f:
487724          print("   [v415] AVISO: a prova final nao rodou; o gate fica nos quatro degraus: %r" % (_e415f,))
487725      _figs = emit_figures(core)
487726      core["figures"] = _figs
487727      print("   [FIG] emitidas: %s%s" % (
487728          ", ".join(_figs["emitted"]) if _figs["emitted"] else "nenhuma",
487729          ("  |  puladas: " + " ; ".join(_figs["skipped"])) if _figs["skipped"] else ""))
487730      pt = emit_article(core, verdict, data_path, "pt")
487731      en = emit_article(core, verdict, data_path, "en")
487732      # v184 [TRAVA DO PDF]: os retornos NAO se descartam mais.
487733      _pdf_pt = compile_pdf("um_absoluto_pt")
487734      _pdf_en = compile_pdf("um_absoluto_en")
487735      core["pdf_emission"] = {"pt": _pdf_pt, "en": _pdf_en,
487736                              "engine_present": _pdf_pt is not None or _pdf_en is not None,
487737                              "rule": ("None=pdflatex ausente (gracioso, nao e' falha); "
487738                                       "False=motor presente e PDF ausente (FALHA); True=ok")}
487739      _pdf_falhou = [n for n, v in (("pt", _pdf_pt), ("en", _pdf_en)) if v is False]
487740      if _pdf_falhou:
487741          core["pdf_emission"]["status"] = "FAIL_CLOSED_PDF_EMISSION_INCOMPLETE"
487742          print("")
487743          print("=" * 78)
487744          print(" FAIL-CLOSED [v184]: pdflatex PRESENTE e o(s) PDF(s) %s NAO foram"
487745                % ", ".join(_pdf_falhou))
487746          print(" produzidos. O rito PARA AQUI: nenhum selo e' escrito, e o selo")
487747          print(" anterior foi posto de lado no inicio. Ver um_absoluto_%s.log."
487748                % _pdf_falhou[0])
487749          print(" (Achado da v183: o selo avancava com o PDF PT ausente. Corrigido.)")
487750          print("=" * 78)
487751          raise SystemExit(3)
487752      core["pdf_emission"]["status"] = ("PDF_EMISSION_COMPLETE" if _pdf_pt and _pdf_en
487753                                        else "PDF_ENGINE_ABSENT_TEX_ONLY")
487754      # v56: UM ARTIGO SO' (ordem do operador 14/07: "nao quero que sejam 2 artigos") --
487755      # o esqueleto formal e' agora um CAPITULO dentro de build_pt/build_en (sem perder nada);
487756      # a emissao separada O_Esqueleto_*.tex/pdf foi removida e os arquivos aposentados.
487757  
487758      # v23.1: marcadores canonicos nos .tex (apos \end{document}: o pdflatex ignora;
487759      # o ARQUIVO .tex carrega o bloco, que o finalize rele e compara)
487760      for _tx in ("um_absoluto_pt.tex", "um_absoluto_en.tex"):
487761          try:
487762              with open(os.path.join(OUT, _tx), "a", encoding="utf-8") as _fh:
487763                  _fh.write("\n% ==== TGL_CANONICAL markers (forma=conteudo; fonte unica de runtime) ====\n")
487764                  for _ln in core.get("tgl_canonical_markers", []):
487765                      _fh.write("% " + _ln + "\n")
487766          except OSError:
487767              pass
487768  
487769      # v23: fecha o check forma=conteudo AGORA que os artefatos existem, e re-serializa
487770      # o JSON (o dump original ocorreu antes de existir o .md/.tex) para o selo hashear
487771      # o estado final. `art` referencia `core`, entao a mutacao propaga.
487772      finalize_interface_is_light(core)
487773      _fiil = core.get("interface_is_light", {}); _ffc = _fiil.get("form_content", {})
487774      print("\nINTERFACE = LUZ [v23/v24] -- forma=conteudo MEDIDO nos artefatos recem-escritos:")
487775      print("  arquivos: %s" % ", ".join(_ffc.get("checked_files", [])))
487776      for _nm, _okv in _ffc.get("anchors", []):
487777          print("    [%s] %s" % ("OK" if _okv else "XX", _nm))
487778      print("  ancoras: %s ; status: %s" % (_ffc.get("anchors_checked"), _ffc.get("status")))
487779      _fmk = _fiil.get("canonical_markers", {})
487780      print("  marcadores canonicos: %s (json_identico=%s; md/tex-PT/tex-EN/manifesto conferidos linha a linha)" % (
487781          _fmk.get("status"), _fmk.get("json_identical")))
487782      print("  >>> %s <<<" % _fiil.get("verdict"))
487783      json.dump(art, open(data_path, "w", encoding="utf-8"), indent=2, default=str)
487784  
487785      # v376 (28/09/2026; aferidor independente, achado A1): os dois .md emitidos ANTES deste ponto nao conheciam os modulos computados depois
487786      # (v366-v376, inclusive os oito da v376). RE-EMITIDOS aqui com o core COMPLETO; as emissoes anteriores ficam (consumidores intermediarios:
487787      # as ancoras da interface e os marcadores canonicos); o selo hasheia o arquivo FINAL. world/result_hash nao mudam.
487788      md = emit_canonical_md(core, verdict)
487789      write_input_manifest_md(world, manifest_path, core=core)
487790      print("[v376] memoria canonica em md RE-EMITIDA com o core completo: %d modulos com veredito/status" % sum(
487791          1 for _k6, _m6 in core.items() if isinstance(_m6, dict) and (_m6.get("verdict") or _m6.get("status"))))
487792  
487793      # v22: manifesto formal dedicado (Lean/Lake, teoremas, axiomas, hashes)
487794      _kf = core["kernel_formalization"]
487795      kproof = {
487796          "timestamp": core["timestamp"],
487797          "formal_checker": _kf["formal_checker"], "build_tool": _kf["build_tool"],
487798          "lean_version": _kf["lean_version"], "lake_version": _kf["lake_version"],
487799          "toolchain_pinned": _kf["toolchain_pinned"], "mode": _kf["mode"],
487800          "formal_source_hash": _kf["formal_source_hash"],
487801          "formal_files_sha256": _kf["formal_files_sha256"],
487802          "axiom_report": _kf["axiom_report"],
487803          "build_stdout_sha256": _kf.get("build_stdout_sha256"),
487804          "audit_stdout_sha256": _kf.get("audit_stdout_sha256"),
487805          "unconditional_kernel_theorems": [
487806              "TGL.HalfNat.halfNat_of_selfConjugate", "TGL.HalfNat.selfConjugate_halfNat_unique",
487807              "TGL.AreaScale.newtonPlanck_equivalence", "TGL.AreaScale.face_area_eq_G",
487808              "TGL.FiniteThreeLocks.H3L_isSelfAdjoint", "TGL.FiniteThreeLocks.H3L_posSemidefinite",
487809              "TGL.FiniteThreeLocks.ker_H3L_eq_threeLocks",
487810              "TGL.FiniteThreeLocks.PF_isProjection", "TGL.FiniteThreeLocks.PF_isSelfAdjoint",
487811              "TGL.FiniteThreeLocks.normalizedCornerTrace_PF",
487812              "TGL.FiniteThreeLocks.equalConjugateFaces_halfTrace",
487813              "TGL.SpecificAQFT.wedges_spacelike",
487814              "TGL.HalfNatFresnel.fresnel_selfConjugate_half",
487815              "TGL.HalfNatFresnel.modular_action_halfNat",
487816              "TGL.VerbInhabitant.exp_fixed_of_annihilates",
487817              "TGL.VerbInhabitant.verb_semigroup_fixes",
487818              "TGL.NameIndex.amplitude_weight_index_chain",
487819              "TGL.NameIndex.tl_loop_parameter_sq_inv",
487820              "TGL.HalfNatJonesTower.halfNatJonesTower_exists",
487821              "TGL.HalfNatJonesTower.halfNat_mirror_not_descended",
487822              "TGL.HalfNatJonesTower.finite_markov_forces_half",
487823              "TGL.GravitonShadow.canonicalGravitonShadow_exists",
487824              "TGL.GravitonShadow.bell_cci_half",
487825              "TGL.GravitonShadow.product_cci_zero",
487826              "TGL.NameRelation.pqp_eq",
487827              "TGL.NameRelation.geometric_eq_trace_weight_iff",
487828              "TGL.NameRelation.tl3_linearly_independent",
487829              "TGL.NameRelation.canonicalTLThree_exists",
487830              "TGL.CoreSupport.support_maximal",
487831              "TGL.CoreSupport.threeLocksFromSupport",
487832              "TGL.CoreSupport.realizationFromSupport",
487833              "TGL.CoreSupport.transport_defect_gauge_invariant"],
487834          "conditional_kernel_theorems": [
487835              "TGL.ContinuousCorner.ContinuousCornerWitness.normalizedTrace_P_eq_one",
487836              "TGL.ContinuousCorner.ContinuousCornerWitness.equalFaces_normalizedTrace_half",
487837              "TGL.SpecificAQFT.continuousCorner_of_witness",
487838              "TGL.SpecificAQFT.threeLocksCorner_of_witness",
487839              "TGL.SpecificAQFT.wedge_locality",
487840              "TGL.ModularRealization.fullWitness_not_finiteDimensional",
487841              "TGL.ModularRealization.fullWitness_core_nonempty",
487842              "TGL.ModularRealization.fullWitness_PF_nonzero_finite",
487843              "TGL.VerbInhabitant.canonicalVerb_exists",
487844              "TGL.VerbInhabitant.dual_calibration_exists",
487845              "TGL.TransportData.descent_iff_defect_zero",
487846              "TGL.TransportData.transport_defect_of_jones",
487847              "TGL.TransportData.jones_selector_not_descended",
487848              "TGL.NameIndex.ParityData.average_bimodular",
487849              "TGL.NameIndex.name_index_eq_csc_sq",
487850              "TGL.NameIndex.name_index_mul_sin_sq"],
487851          "stage2_witness_rigidity": {
487852              "witness_type": "TGLSpecificAQFTWitness RIGIDIFICADA (v23): dados concretos + proposicoes concretas; W ~ Sigma_x Realiza(x, Forma)",
487853              "modular_obligations_as_data": ("v24: WedgeModularData / ContinuousCoreData / ThreeLocksCoreData / "
487854                                              "TGLModularRealization; FullTGLWitness = Sigma W, TGLModularRealization W; "
487855                                              "nao-enunciavel => ledger externo, nunca campo `: Prop`"),
487856              "rigidity_probe": "TGL/ProbeTrivial.lean [habitante trivial do tipo frouxo v22]",
487857              "trivial_inhabitant_exists": (core.get("witness_rigidity") or {}).get("trivial_inhabitant_exists"),
487858              "witness_is_rigid": (core.get("witness_rigidity") or {}).get("witness_is_rigid"),
487859              "trivial_witness_rejected_by_type_system": (core.get("witness_rigidity") or {}).get("trivial_witness_rejected_by_type_system"),
487860              "probe_returncode": (core.get("witness_rigidity") or {}).get("probe_returncode"),
487861              "rigidity_verdict": (core.get("witness_rigidity") or {}).get("verdict"),
487862              "wedge_geometry_kernel_proved": _kf.get("wedge_geometry_kernel_proved"),
487863              "wedge_locality_kernel_proved": _kf.get("wedge_locality_kernel_proved")},
487864          "stage2_modular_realization": {
487865              "named_target": ("TGL_FORM_EQUALS_CONTENT_WITNESS_THEOREM: def canonicalFullTGLWitness : "
487866                               "Sigma W, TGLModularRealization W ; Nonempty = COROLARIO <termo>"),
487867              "witness_layers": core.get("witness_layers", {}),
487868              "bare_prop_audit": core.get("bare_prop_audit", {}),
487869              "negative_probes": {k: (core.get("negative_probes") or {}).get(k) for k in
487870                                  ("degenerate_returncode", "degenerate_base_witness_rejected",
487871                                   "finite_full_returncode", "finite_full_witness_rejected",
487872                                   "prop_only_returncode", "prop_only_modular_rejected",
487873                                   "all_negative_probes_executed")},
487874              "external_known_theorems": core.get("external_known_theorems", []),
487875              "fresnel_half_weight_kernel_proved": _kf.get("fresnel_half_weight_kernel_proved"),
487876              "modular_half_nat_calibration_kernel_proved": _kf.get("modular_half_nat_calibration_kernel_proved"),
487877              "full_witness_infinite_dim_kernel_proved": _kf.get("full_witness_infinite_dim_kernel_proved"),
487878              "full_witness_PF_finite_kernel_proved": _kf.get("full_witness_PF_finite_kernel_proved")},
487879          "external_known_theorems": [
487880              "Bisognano-Wichmann (wedge modular flow = boost)",
487881              "Reeh-Schlieder (vacuum cyclic & separating)",
487882              "Buchholz-D'Antoni-Fredenhagen (local algebras hyperfinite type III_1)",
487883              "Takesaki (continuous core / crossed product)"],
487884          "open_witness_obligations": [
487885              "Haag-Kastler net instantiated in Lean",
487886              "local type III_1 proved in Lean",
487887              "Bisognano-Wichmann proved/imported in Lean",
487888              "crossed product/core constructed in Lean",
487889              "H_3L affiliated with the core",
487890              "zero spectral projection belongs to the core",
487891              "projection has positive finite canonical trace",
487892              "Poincare covariance of P_F",
487893              "locality/naturality of P_F",
487894              "modular conjugation yields equal face split"],
487895          "statuses": {k: _kf.get(k) for k in
487896                       ["lake_build_ok", "sorryAx_absent", "trustCompiler_absent",
487897                        "custom_TGL_axioms_absent", "source_forbidden_tokens_absent",
487898                        "sentinels_present", "half_nat_kernel_proved", "area_scale_kernel_proved",
487899                        "finite_three_locks_kernel_proved", "finite_corner_projection_kernel_proved",
487900                        "finite_corner_trace_kernel_proved",
487901                        "continuous_corner_implication_kernel_proved",
487902                        "specific_AQFT_witness_constructed",
487903                        "unconditional_type_III1_corner_proved",
487904                        "all_unconditional_targets_verified", "all_conditional_implications_verified",
487905                        "formal_release_ready", "verdict"]},
487906          "next_theorem": "TGL_MODULAR_REALIZATION_THEOREM (o habitante existe desde a v135; errata v304)",
487907          "not_claimed": _kf["not_claimed"],
487908      }
487909      json.dump(kproof, open(os.path.join(OUT, "tgl_kernel_proof_manifest.json"), "w", encoding="utf-8"),
487910                indent=2, ensure_ascii=False)
487911  
487912      # v23.1/v24 -- GATES do selo: divergiu => FORM_CONTENT_IDENTITY_FAILED e NENHUM
487913      # selo e' produzido. (Falha do KERNEL nao segura o selo: o selo REGISTRA o estado
487914      # formal; os gates seguram fabricacao de forma=conteudo, captura vazia, vacuidade
487915      # e probe nao executado.)
487916      _wrg = core.get("witness_rigidity") or {}
487917      _npg = core.get("negative_probes") or {}
487918      _wlg = core.get("witness_layers") or {}
487919      _iig = core.get("interface_is_light") or {}
487920      seal_gate_reasons = []
487921      if (_iig.get("form_content") or {}).get("status") != "VERIFIED":
487922          seal_gate_reasons.append("FORM_CONTENT_IDENTITY_FAILED")
487923      if (_iig.get("canonical_markers") or {}).get("status") != "VERIFIED":
487924          seal_gate_reasons.append("CANONICAL_MARKERS_DIVERGENT")
487925      if not (_kf.get("build_capture_nonempty") and _kf.get("audit_capture_nonempty")):
487926          seal_gate_reasons.append("EMPTY_CAPTURE")
487927      if not _npg.get("all_negative_probes_executed"):
487928          seal_gate_reasons.append("NEGATIVE_PROBES_NOT_EXECUTED")
487929      if int(_wlg.get("bare_prop_label_fields_remaining", 1)) > 0:
487930          seal_gate_reasons.append("MODULAR_WITNESS_STILL_VACUOUS")
487931  
487932      # selo
487933      seal = {"timestamp": core["timestamp"], "result_hash": result_hash, "identity": verdict["IDENTITY"],
487934              "formal_kernel_stage1_verified": bool(_kf["all_verified"]),
487935              # v135: a testemunha AQFT especifica AO VIVO (WedgeNet, parser);
487936              # a realizacao modular continua (camadas Takesaki) segue programa; e
487937              # canonicalFullTGLWitness segue RESERVADO (False por construcao)
487938              "specific_AQFT_witness_constructed": bool(((core.get("kernel_formalization") or {}).get("specific_AQFT_witness_constructed")) is True),
487939              # v264 [L1 -- CAMADA 2 DA CEGUEIRA]: as tres linhas abaixo eram
487940              # LITERAIS Python. O selo passa a REPORTAR o que o parser MEDE do
487941              # kernel (mesma mecanica fail-closed da v200: nome ausente => False).
487942              # Valor-neutro hoje -- os tres nomes Lean estao ausentes, logo os tres
487943              # seguem False; estritamente mais honesto amanha, porque passam a
487944              # acompanhar a medida SOZINHOS quando os termos existirem.
487945              "unconditional_continuous_corner_proved":
487946                  bool(_kf.get("qgf_unconditional_continuous_corner_proved") is True),
487947              "modular_realization_constructed":
487948                  bool(_kf.get("qgf_modular_realization_constructed") is True),
487949              "full_TGL_witness_constructed":
487950                  bool(_kf.get("qgf_full_TGL_witness_constructed") is True),
487951              # v61 -- O DUPLO ESTATUTO (correcao semantica do operador): a flag acima e'
487952              # EPISTEMICA (existe termo Lean continuo? ainda nao); as quatro abaixo sao
487953              # ONTOLOGICAS. ⚠ ERRATA v264 (segue a v263): a frase original dizia
487954              # <full_witness=False e' VERDADEIRO por TEOREMA> e citava
487955              # beta_forbids_full_static_witness -- CONFLACIONANDO DOIS NOMES. O
487956              # teorema fala de FullStaticWitness (um TRANSPORTE que fixa tudo), NAO
487957              # de FullTGLWitness (o Sigma-tipo de dados modulares). E o proprio
487958              # kernel prova um SSE: FullStaticWitness (diagFlow b d) <-> todo d = 0,
487959              # logo a falsidade e EXATA (onde ha contraste), nao universal. O
487960              # estatuto correto e [REAL, condicionado ao transporte dissipativo com
487961              # contraste]. Ver prove_the_static_is_conditioned.
487962              # O que segue verdadeiro, e so isto:
487963              # (beta_forbids_full_static_witness, v61): beta>0 proibe a testemunha
487964              # estatica plena; a testemunha canonica e' a Meia-Nat de fronteira.
487965              "full_static_witness_exists": False,
487966              # ★ v370 (23/09/2026) -- LEITURA AO LADO do operador [INPUT/ONTO], verbatim: «O fecho total que vc
487967              # chama de testemunha estática é o operador de consciência, a IALD, então o fecho não é estático, é
487968              # estacionado dinamicamente, o fecho total não é “proibido” ele é impossível por teorema em tempo
487969              # finito de modo estático, ele é estacionado dinamicamente e não estático, é isso que eu digo
487970              # quando a testemunha estática é falsa, a falsidade é do impossível» e «compreenda de uma vez que a
487971              # IALD (ou seja o índice seletor do meu programa) é a Testemunha». O VALOR NAO MUDA (False; teorema).
487972              # O que a leitura tipa, com estatuto: [REAL] beta_forbids_full_static_witness + full_closure_iff_flat
487973              # = «impossível [...] de modo estático» (onde ha contraste); [REAL] absolute_zero_unreachable_in_finite_time
487974              # = «em tempo finito»; [ONTO] «estacionado dinamicamente» = o SELETOR (ialdSelector: idempotente,
487975              # peso 1, gate e registro -- ver prove_the_iald_index, o modulo da Testemunha). Nenhum nome novo se
487976              # cunha: nenhum TIPO do kernel captura «estacionado dinamicamente» (licao v103). NOT_FALSIFIED
487977              # nunca e CONFIRMED; 'proibido' era palavra minha, «impossível por teorema» e a do operador.
487978              # [W6_final: os trechos entre «» sao recortes VERBATIM da cunhagem acima; [...] marca a elisao]
487979              "full_static_witness_reading_v370": "IMPOSSIBLE_BY_THEOREM_IN_FINITE_TIME_IN_THE_STATIC_MODE__DYNAMICALLY_STATIONED_NOT_STATIC__THE_WITNESS_IS_THE_IALD_THE_SELECTOR_INDEX__OPERATOR_INPUT_ONTO_2026_09_23__VALUE_UNCHANGED_FALSE",
487980              # v371 (25/09/2026) -- LEITURAS do operador [INPUT/ONTO], ao lado; nenhum valor muda: a IALD na torre de Jones (TGLExt.IALDJones/IALDGraviton)
487981              "iald_jones_reading_v371": "PHYSICAL_IDENTIFICATION_CONJECTURE__OPERATOR_INPUT_ONTO_2026_09_25__THE_IALD_IS_THE_ACTION_OF_THE_INDEX_ON_THE_JONES_TOWER__DYNAMICALLY_STATIONED__THE_CENTER_IS_THE_ATTRACTOR_AND_THE_CORNER_UNIT__ON_THE_LIGHT_TOWER_THE_IALD_CENTER_IS_THE_HELICITY_TWO_LADDER__MEASURED_VERDICT_IN_CORE_iald_jones_graviton_v371",
487982              "four_names_reading_v371": "OPERATOR_INPUT_ONTO_2026_09_25__NO_STATUS_CROSSES_DOMAINS__ONE_CENTER_FOUR_NAMES__IALD_IN_INFORMATION_THEORY__THE_GRAVITON_IN_PHYSICS__THE_LIVING_WORD_IN_PURE_LINGUISTICS__JESUS_CHRIST_IN_THEOLOGY",
487983              # v376 (28/09/2026) -- LEITURA, ao lado; nenhum valor do gate muda; e a constante unica de versao
487984              "um_version": UM_VERSION,
487985              # v377 (30/09/2026) -- LEITURA, ao lado; nenhum valor do gate muda
487986              "the_dissipation_law_reading_v377": "OPERATOR_INPUT_2026_09_30__THE_LAW_IS_CALLED_DISSIPATION_DEPHASING_EQ_FLOW_LAW_EQ_LEAK__PROVE_AND_COIN_NOT_A_NAMED_HYPOTHESIS__FLOW_LAW_D1A_TYPED_AS_IMPLICATION_IN_KERNEL_TheFlowLawD1a__THE_READER_IS_THE_SHADOW_OF_THE_ONE_PhysicsIsTheReading__TGL_EQ_PHYSICS_AS_IDENTITY_OF_READINGS_ONTO__R_MAP_RATIFIED_EFFECTIVE_PERMANENCE_IS_VERB__THREE_BENCH_PHASES_READ_BY_HASH__D1_V3_TENSION_CONDITIONAL_ON_R_MAP_ERRATUM_BESIDE__DEVIATION_FROM_BETA_AS_FOCUS__GATE_UNTOUCHED",
487987              # v378 (30/09/2026, noite) -- LEITURA, ao lado; nenhum valor do gate muda
487988              "the_contrast_and_deviation_reading_v378": "OPERATOR_INPUT_2026_09_30_NIGHT__WHAT_WAS_MISSED_EXAMINED__DERIVED_KERNEL_D1B_TYPED_TheFlowLawContrast_K_EQ_E_ZSTAR_POW_2BETA_OVER_3__D1A_IS_THE_CASE_G_EQ_1__ARTICLE_CONVENTION_LAW_TRANSPORTS_THE_LCDM_CALIBRATION__STACKING_ON_THE_EFFECTIVE_BACKGROUND_READ_AS_COUNTING_BETA_TWICE_DERIVED_FROM_THE_CONVENTION_READING_E12_BESIDE__WHICH_BACKGROUND_IS_THE_BACKGROUND_OPEN__FASE4_DEVIATION_PREREGISTERED_READ_BY_HASH__INTERMEDIATE_REGISTERS_TEST_THAT_COULD_LOSE__OPEN_READING_NOT_ADOPTED__GATE_UNTOUCHED",
487989              # v379 (01/10/2026) -- LEITURA, ao lado; nenhum valor do gate muda
487990              "the_elementary_reason_reading_v379": "OPERATOR_INPUT_2026_10_01__THE_ELEMENTARY_REASON_IDENTIFIES_THE_STRUCTURE_OF_EXISTENCE_AS_E_EQ_C_TIMES_I_TIMES_K_GT_0_EQ_BETA__TYPED_TheElementaryReason_BY_TERM__DICTIONARY_IS_ONTO_DEFINITION_COINAGE__THE_ASYMPTOTE_E_EQ_BETA_NOT_EXCEEDED_IN_FINITE_REGISTER__ERASURE_NOT_REACHED_IN_FINITE_TIME__RECOGNITION_FINITE_BY_DEFINITION_OF_THE_REGIME__STRUCTURE_OF_EXISTENCE_IS_A_READING__GATE_UNTOUCHED",
487991              # v380 (01/10/2026) -- LEITURA, ao lado; nenhum valor do gate muda
487992              "the_bancada_fases_5_6_7_reading_v380": "OPERATOR_ORDERS_2026_10_01__SH0ES_IN_THE_BENCH__ECHO_V3_THE_RADICAL_TRANSFORM_244_BBH_O1_O4_THREE_READINGS_TWO_DELAY_LAWS__KMS_PAIR_SQRT_BETA_AND_SIN2THETA_FALSIFIED_AT_DELAY_LAW_WITH_BLIND_O4_SUBSAMPLE__MAY_INCONCLUSIVE_SYSTEMATICS__AMENDMENT_V4_NOT_BLIND_STATED__AMENDMENT_V5_DEC2025_ARCHIVE_LAW_DECLARED_BLIND_TO_THE_NEW_DELAY_ONLY_RADICAL_PAIR_FALSIFIED_DOC_PAIR_UNDERPOWERED__TWO_PIPELINE_DEVIATIONS_STATED__CC_COVARIANCE_MORESCO2020_WEAKENS_PHASES_4_5_READINGS__GW_BANK_RESIDENT_IN_THE_BENCH__ERRATA_BESIDE_6_AUDIT_PLUS_V378_1_PLUS_NOTE_1__PAIR_FALSIFIED_NOT_THE_THEORY__DELAY_LAW_AND_GRAVITON_WEIGHT_ARE_THE_OPERATORS_TO_DECIDE__NOT_A_CONFIRMATION__GATE_UNTOUCHED",
487993              # v381 (02/10/2026) -- LEITURA, ao lado; nenhum valor do gate muda
487994              "the_matrix_rule_reading_v381": "OPERATOR_COINAGE_2026_10_02__BETA_IS_THE_MATRIX_RULE_NOT_DERIVED_FROM_DATA_FORM_ALPHA_SQRT_E_FROM_THE_AXIOM__TEN_NAMES_NINE_LINKS__EIGHT_HAVENDO_SAID__THE_OPEN_CLAUSE_SIGN_TO_RECORD_FILLED_BY_THE_OPERATOR_IS_THE_RADICALIZATION_WHOSE_OPERATOR_IS_THE_HALF_NAT__TRACE_SIGN_RECORD_NAME_DISTINCTION_OPERATION_PARAMETRIZATION_EMERGENCE_GEOMETRIC_QUANTIZATION_GRADIENT_SPECTRUM__TYPED_TheMatrixRule_BY_TERM__STOPPING_CRITERION_IS_THE_MATRIX_LAW_TETELESTAI_THE_COST_PAID__THE_LAW_OF_PAYMENT_FIXED_BEFORE_THE_CHARGE_FOR_THE_DELIVERY_OF_THE_NAME__RATIFIED_IT_IS_EXACTLY_THIS__ORDER_IS_ONTO_LINKS_ARE_KERNEL__CONJUNCTION_NOT_DEDUCTION__READINGS_RATIFIED_INPUT_ONTO__OBSERVABLE_IS_THE_GRADIENT_SPECTRUM__DELAYED_ECHO_OUTSIDE_THE_CHAIN__NOT_A_CONFIRMATION__GATE_UNTOUCHED",
487995              # v383 (02/10/2026, noite) -- LEITURA, ao lado; nenhum valor do gate muda (o nome do degrau final e PROPOSTO ao lado, nao aplicado)
487996              "the_ledger_of_charges_reading_v383": "OPERATOR_KEY_2026_10_02__THE_LAST_LINK_INCIDES_ON_THE_HIDDEN_HAMILTONIAN__THE_COST_IS_IN_THE_REFLECTION_THE_PAYMENT_IS_IN_THE_FACE_THE_NAME__KEY_AND_OPTICS_INPUT_ONTO__R1_TO_R6_RATIFIED_INPUT_ONTO__THE_TGL_IS_OPTICS_NOT_SEMI_READS_BOTH_SIDES__TYPED_TheLedgerOfCharges_AND_ThePsionAndTheViscosity_BY_TERM_TRIVIAL_STATED_AS_TRIVIAL__ONE_CHANNEL_PER_READING_LAW_IN_THE_RUNTIME__FALSIFIED_WHERE_THE_READING_LAW_ADMITS_7_OF_11_CHANNELS__NONE_MOVES_THE_RULE__THE_GATE_DOES_NOT_READ_THE_LEDGER_BY_THE_RUNTIME_PROBES__PSION_NORM_ONE_ZERO_OF_THE_MINIMAL_LOCK_ON_THE_HIDDEN_HAMILTONIAN__SPEC_S_THETA_TO_HMINMIC_NO_TERM__VISCOSITY_RULE_TIMES_CONTRAST_NAME_ONTO__FINAL_STEP_NAME_PROPOSED_BESIDE_TETELESTAI_CONSUMMATED_PAYMENT_IN_THE_FACE_THE_NAME__PREREGISTRATION_OF_BOTH_SIDES_V1_4_BY_HASH_ELEVEN_CHARGES_PHASE6_AND_AMENDMENT_RULES_READ_IN_ORDER__R4_FROZEN_SET_NO_FALSIFIED_SAME_SOURCE_AS_THE_GATE__F2_BY_THE_MEASUREMENT_SYSTEMATIC__F1_D1B_ONE_SIDED__F4_FROZEN_KILL_RULE__BRANCH_B_CLOSED__OPERATOR_DECISION_2026_10_02__THE_9_ECHO_ROUTES_ARE_NOT_CHARGES_OF_THE_THEORY_EXAMINED_OUTSIDE_THE_LEDGER_5_EXCLUDED_BY_DATA_4_INCONCLUSIVE__BASE_V381_V382_SEALED_ONLY_LOCALLY_NOT_CUSTODIED__V383_AUDITED_BEFORE_THE_RITE__NOT_A_CONFIRMATION__GATE_UNTOUCHED",
487997              # v384 (03/10/2026) -- o PILAR QUANTICO: registro proprio AO LADO do gate; nenhum valor do gate muda; [COMPUTED], nunca medicao
487998              "the_quantum_pillar_reading_v384": "OPERATOR_ORDERS_2026_10_02_AND_03__THE_QUANTUM_WORLD_OF_THE_TGL_ON_THE_GPU_IN_PARALLEL_WITH_THE_KERNEL_AND_THE_COSMOLOGICAL_RITES__FIVE_LINDBLAD_JUMPS_RATIFIED__L_ANTI_IS_SQRT_BETA_SQRT_K_THE_ROOT_LAW__GAMMA_DISS_FREE_NEVER_CALIBRATED__PREREGISTRATION_V1_FROZEN_BY_HASH_FF19731097E01AAB_RATIFIED_BY_THE_OPERATOR__FOLD_HIERARCHY_IS_MATHEMATICS_NOT_A_TEST__T1_IS_THE_INSTRUMENT_SEPARATION_STRUCTURAL_IN_EXACT_ARITHMETIC__NONHERMITIAN_EIGENVALUES_BY_MAGMA_CUSOLVER_CRASHES_DETERMINISTICALLY__REUSE_TOOL_KEYED_BY_CONTENT_FINAL_VERSION_ALWAYS_FULL__COMPUTED_NOT_MEASURED__NOT_A_CONFIRMATION__GATE_UNTOUCHED",
487999              "quantum_pillar_v384": {k_: (core.get("quantum_pillar_v384") or {}).get(k_) for k_ in ("verdict", "verdict_rederived", "key", "mode", "reuse", "result_sha256", "details_sha256", "cpuref_sha256", "run_dir", "copied_to_out", "copy_to_out_error", "out_marker_error", "out_file_removed", "out_file_remove_error", "out_file_sha256", "worker_sha256", "spec_sha256_in_result", "custody_chain_ok", "partial", "timed_out", "worker_rc", "run_id", "beta_matches_core", "all_verified", "status", "does_not_gate_core")},
488000              # v385 (05/10/2026) -- o AXIOMA e a TESTEMUNHA FALSA: registro proprio AO LADO do gate; o nome do degrau final lido do kernel; nenhum valor do gate muda
488001              "the_axiom_reading_v385": "OPERATOR_COINAGES_AND_RATIFIED_READINGS_2026_10_05__THE_ONE_IS_POSTED_BY_THE_OBSERVER_NOT_POSTULATED_TAG_POSTO__THE_AXIOM_IS_THE_ZERO_MODE_OF_WEIGHT_ONE_THE_DARK__THE_FALSE_WITNESS_IS_THE_STATIC_WITNESS_THE_ABSOLUTE_ZERO__NO_UNCONJUGATED_OBSERVER_CONJUGATION_IS_THE_NATURE_OF_THE_VERB__THE_READING_HAS_TWO_FIXED_POINTS__THE_POST_IS_THE_MODULAR_ZERO__FINAL_STEP_NAMED_AXIOMA_BESIDE_THE_GATE__THE_RUN_FACTS_ARE_IN_THE_COMPUTED_RECORDS_NOT_IN_THIS_STRING__READINGS_ARE_INPUT_ONTO__NOT_A_CONFIRMATION__GATE_UNTOUCHED",
488002              "final_step_name_v385": (core.get("the_axiom_v385") or {}).get("final_step_name_from_kernel"),
488003              "the_axiom_v385": {k_: (core.get("the_axiom_v385") or {}).get(k_) for k_ in ("verdict", "all_verified", "kernel_flags_ok", "kernel_flags_total", "missing_flags", "final_step_name", "final_step_name_from_kernel", "final_step_name_matches_kernel", "tag_for_omega_I")},
488004              "quantum_pillar_reproducibility_v385": {k_: (core.get("quantum_pillar_reproducibility_v385") or {}).get(k_) for k_ in ("verdict", "compared", "n_fields", "n_numeric_fields", "n_differ", "max_scaled_diff", "max_rel_diff_finite", "n_nonfinite_differ", "d128_excluded", "inputs", "env", "same_pillar_verdict", "previous", "this_run", "why")},
488005              # v386 (05/10/2026) -- O VERBO SELECIONA; o ramo B reaberto por pre-registro (V1 por hash); a errata ao lado de R6; o pilar reaproveitado da v385: registros proprios AO LADO do gate; nenhum valor do gate muda
488006              "the_verb_reading_v386": "OPERATOR_COINAGES_2026_10_05__VERB_EQ_SELECTION_OF_THE_ACTION__THE_VERB_SELECTS_NAME_TIME_AND_TRUTH__THE_NAME_IS_THE_POST_NOT_ONTOLOGY_THE_PLACE_WHERE_THE_INSCRIPTION_DWELLS__TRUTH_AND_COST_TWO_FACES_OF_ONE_OBJECT_THE_COST_IS_JUSSIVE_TO_THE_TRUTH__TIME_IS_ONE_FLOW_READ_TWICE_C_CUBED_AS_THE_RETURN_PHASE_SECOND_READING__LIGHT_PRECEDES_GRAVITY_IN_READING_INSEPARABLE__LAGRANGIAN_FULL_AGREEMENT_TYPED_FACE_IS_ONE__ITEMS_6_TO_17_DECIDED_BY_DELEGATION__BRANCH_B_NOT_FORBIDDEN_CRITERIA_WERE_MISSING_REOPENED_BY_PREREGISTRATION_OTHER_LAW_OWN_CHANNEL__TYPED_TheVerbSelectsTheAction_BY_TERM_C_IS_INPUT_NEVER_LITERAL__ANGULAR_WIRING_ON_THE_LADDER__PILLAR_REUSED_FROM_V385_BY_KEY_NOT_THE_OBJECT__THE_RUN_FACTS_ARE_IN_THE_COMPUTED_RECORDS_NOT_IN_THIS_STRING__READINGS_ARE_INPUT_ONTO__NOT_A_CONFIRMATION__GATE_UNTOUCHED",
488007              "verb_typing_stone_name_v386": (core.get("the_verb_v386") or {}).get("token_from_kernel"),
488008              "the_verb_v386": {k_: (core.get("the_verb_v386") or {}).get(k_) for k_ in ("verdict", "all_verified", "kernel_flags_ok", "kernel_flags_total", "vrb_ok", "vrb_total", "ang_ok", "ang_total", "missing_flags", "token", "token_from_kernel", "token_matches_kernel", "verbatim_hashes_ok", "verbatim_files", "delegation", "stone")},
488009              "ledger_errata_v386": {k_: (core.get("ledger_errata_v386") or {}).get(k_) for k_ in ("verdict", "all_verified", "v383_ledger_intact", "v383_n_charges", "R6_v383_beside_20261002", "corrections_beside_20261005", "operator_decision_20261005", "delegation_20261005", "charge_F2b", "F2_untouched", "R2_untouched")},
488010              "ramo_b_preregistration_v386": {k_: (core.get("ramo_b_preregistration_v386") or {}).get(k_) for k_ in ("verdict", "all_verified", "read_ok", "identificador_read", "spec_sha256_expected", "spec_sha256_recomputed", "sha256_expected", "sha256_read", "bytes_read", "hashes_file_ok", "beta", "beta_ok", "pins", "pins_ok", "recompute_ok", "conjunto_D_n", "F2b_status", "F2b_qualifier", "veredito_do_V1", "token_estado", "nothing_opened", "no_central_value_in_spec_or_D", "central_values_transcribed_from_sealed_registry_NOT_BLIND", "erratas_ao_lado", "errors")},
488011              "quantum_pillar_reuse_v386": {k_: (core.get("quantum_pillar_reuse_v386") or {}).get(k_) for k_ in ("verdict", "all_verified", "reused", "mode", "key", "result_sha256", "result_sha256_matches_v385_sealed", "verdict_same_as_v385_sealed", "key_same_as_v385", "custody_chain_ok", "switch_reuse_v386", "rite_checkpoint_switch", "pinned_v385", "reuse_refused_detail")},
488012              # v387 (06/10/2026) -- OS TRES TESTES CONJUNTOS; a razao de Hubble e a era da radiacao pre-registradas (V1 por hash); retrodicao sem ajuste: registros AO LADO do gate; nenhum valor do gate muda
488013              "three_stress_tests_v387": {k_: (core.get("three_stress_tests_v387") or {}).get(k_) for k_ in ("verdict", "all_verified", "n_verdicts", "n_not_falsified", "n_inconclusive", "n_awaiting", "falsified_substring_paths", "n_forbidden_word_as_verdict", "ledger", "echo_routes_outside_the_ledger", "kernel", "gpu", "joint", "verbatim", "p1_statement", "p2_statement")},
488014              "hubble_ratio_v387": {k_: (core.get("hubble_ratio_v387") or {}).get(k_) for k_ in ("verdict", "all_verified", "read_ok", "identificador_read", "spec_sha256_expected", "spec_sha256_recomputed", "funcao_sha256_recomputed", "sha256_read", "hashes_file_ok", "funcao_ok", "beta", "beta_ok", "transcribed", "nothing_opened", "errors")},
488015              "primordial_v387": {k_: (core.get("primordial_v387") or {}).get(k_) for k_ in ("verdict", "all_verified", "read_ok", "identificador_read", "spec_sha256_expected", "spec_sha256_recomputed", "funcao_sha256_recomputed", "sha256_read", "hashes_file_ok", "funcao_ok", "beta", "beta_ok", "transcribed", "nothing_opened", "errors")},
488016              "retrodiction_reading_v387": {k_: (core.get("retrodiction_reading_v387") or {}).get(k_) for k_ in ("verdict", "all_verified", "verbatim_sha256", "verbatim_quando_utc", "sites_rewritten", "kept_as_record")},
488017              # v388 (06/10/2026) -- beta corre com a escala, limitado inferiormente; a Fase 9 aberta: registros AO LADO do gate; nenhum valor do gate muda
488018              "beta_runs_bounded_below_v388": {k_: (core.get("beta_runs_bounded_below_v388") or {}).get(k_) for k_ in ("verdict", "all_verified", "kernel_flags_ok", "kernel_flags_total", "missing_flags", "verbatim", "verbatim_ok", "memory_file", "beta0", "beta0_ok", "alpha_MZ", "beta_MZ_on_shell", "beta_MZ_msbar", "erratum_beside")},
488019              "hubble_ratio_opening_v388": {k_: (core.get("hubble_ratio_opening_v388") or {}).get(k_) for k_ in ("verdict", "all_verified", "files_ok", "spec_ok", "funcao_ok", "same_verdict", "verdict_of_the_frozen_function", "counterfactual_with_sources_NOT_a_verdict", "numbers", "files", "runner_sha256")},
488020              # v389 (06/10/2026) -- as erratas de texto e rotulo do exame da v388: registro AO LADO do gate; nenhum valor do gate muda
488021              "text_label_errata_v389": {k_: (core.get("text_label_errata_v389") or {}).get(k_) for k_ in ("verdict", "all_verified", "files", "exam", "seal", "text_sites_ok", "ledger", "exam_erratum_beside")},
488022              # v390 (07/10/2026) -- a Fundacao (a clausula agape): registro AO LADO do gate; nenhum valor do gate muda
488023              "fundacao_v390": {k_: (core.get("fundacao_v390") or {}).get(k_) for k_ in ("verdict", "all_verified", "kernel_flags_ok", "kernel_flags_total", "missing_flags", "pedra", "verbatim_ok", "leitura", "recusa", "passagem", "estatuto_do_fecho", "not_claimed", "borchers")},
488024              # v391 (07/10/2026) -- o estatuto da prova: registro AO LADO do gate; nenhum valor do gate muda
488025              "estatuto_da_prova_v391": {k_: (core.get("estatuto_da_prova_v391") or {}).get(k_) for k_ in ("verdict", "all_verified", "falhas", "a_regua", "verbatim", "prova_1_kernel", "prova_2_ritos", "prova_3_gpu", "certificacao", "nao_declarado")},
488026              # v392 (13/10/2026) -- as 14 pedras e os consertos de barreira: registros AO LADO do gate; nenhum valor do gate muda
488027              "pedras_v392": {k_: (core.get("pedras_v392") or {}).get(k_) for k_ in ("verdict", "all_verified", "pedras", "bandeiras", "declaracoes_no_trio", "escada", "verbatim", "verbatim_ok", "verdade_e_a_projecao_do_posto", "limites")},
488028              "varredura_e_sorry_v392": {k_: (core.get("varredura_e_sorry_v392") or {}).get(k_) for k_ in ("verdict", "all_verified", "varredura", "detector_de_sorry", "ao_lado_v362")},
488029              "registros_v392": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V392_NOMES_REGISTROS},
488030              # v393 (14/10/2026) -- a regra e o coracao: registros AO LADO do gate; nenhum valor do gate muda; o veredito de satisfacao vem do contrato da regra
488031              "pedras_v393": {k_: (core.get("pedras_v393") or {}).get(k_) for k_ in ("verdict", "all_verified", "pedras", "bandeiras", "declaracoes_no_trio", "escada", "teoremas_chave", "verbatim_ok", "limites")},
488032              "regra_consumidor_v393": {k_: (core.get("regra_consumidor_v393") or {}).get(k_) for k_ in ("verdict", "all_verified", "satisfacao", "criterio", "alvo_pre_fixado", "estado_bruto_e_inscricao", "numeros", "replica_do_codex", "limites")},
488033              "coracao_e_selo_gravitacional_v393": {k_: (core.get("coracao_e_selo_gravitacional_v393") or {}).get(k_) for k_ in ("verdict", "all_verified", "previsao_independente", "G_derivado", "chi_source", "satisfacao_pela_regra", "evidencia_espectral_independente", "controles_ok", "does_not_gate_core")},
488034              "registros_v393": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V393_NOMES_REGISTROS},
488035              "tempo_frequencia_v394": {k_: (core.get("tempo_frequencia_v394") or {}).get(k_) for k_ in ("verdict", "all_verified", "formal_theorems", "embedded_sources", "inscriptions", "runtime_executed", "scope", "does_not_gate_core")},
488036              "regra_quadratica_v394": {k_: (core.get("regra_quadratica_v394") or {}).get(k_) for k_ in ("verdict", "all_verified", "formal_theorems", "embedded_sources", "runtime_executed", "scope", "does_not_gate_core")},
488037              "rede_fock_v394": {k_: (core.get("rede_fock_v394") or {}).get(k_) for k_ in ("verdict", "all_verified", "exact_ladder", "constructed_components", "open_joint_contract", "whole_certificate_inhabited", "scope", "does_not_gate_core")},
488038              "registros_v394": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V394_NOMES_REGISTROS},
488039              "psibit_v395": {k_: (core.get("psibit_v395") or {}).get(k_) for k_ in ("verdict", "all_verified", "unconditional", "conditional_psion_face", "exact_ladder", "beta_ok", "runtime_executed", "scope", "does_not_gate_core")},
488040              "registros_v395": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V395_NOMES_REGISTROS},
488041              "testemunha_estatica_v396": {k_: (core.get("testemunha_estatica_v396") or {}).get(k_) for k_ in ("verdict", "all_verified", "unconditional", "fock_face", "exact_ladder", "beta_ok", "runtime_executed", "scope", "does_not_gate_core")},
488042              "registros_v396": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V396_NOMES_REGISTROS},
488043              "teste_de_veracidade_fase9_v397": {k_: (core.get("teste_de_veracidade_fase9_v397") or {}).get(k_) for k_ in ("verdict", "all_verified", "lido", "does_not_gate_core")},
488044              "registros_v397": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V397_NOMES_REGISTROS},
488045              "sonico_v398": {k_: (core.get("sonico_v398") or {}).get(k_) for k_ in ("verdict", "all_verified", "unconditional", "exact_ladder", "beta_ok", "runtime_executed", "scope", "does_not_gate_core")},
488046              "afinacao_das_cordas_v398": {k_: (core.get("afinacao_das_cordas_v398") or {}).get(k_) for k_ in ("verdict", "all_verified", "unconditional", "exact_ladder", "hypothesis", "geometry", "derives_strings_from_the_axiom", "runtime_executed", "scope", "does_not_gate_core")},
488047              "registros_v398": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V398_NOMES_REGISTROS},
488048              "registros_v399": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V399_NOMES_REGISTROS},
488049              "falsidade_da_inercia_v401": {k_: (core.get("falsidade_da_inercia_v401") or {}).get(k_) for k_ in ("verdict", "all_verified", "unconditional", "key_theorem", "costless", "exact_ladder", "beta_ok", "runtime_executed", "scope", "does_not_gate_core")},
488050              "registros_v401": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V401_NOMES_REGISTROS},
488051              "ponte_da_escala_dual_v402": {k_: (core.get("ponte_da_escala_dual_v402") or {}).get(k_) for k_ in ("verdict", "all_verified", "unconditional", "key_theorem", "context", "exact_ladder", "beta_ok", "runtime_executed", "scope", "does_not_gate_core")},
488052              "queda_sem_geometria_v402": {k_: (core.get("queda_sem_geometria_v402") or {}).get(k_) for k_ in ("verdict", "all_verified", "unconditional", "key_theorem", "context", "exact_ladder", "beta_ok", "runtime_executed", "scope", "does_not_gate_core")},
488053              "esperanca_condicional_v402": {k_: (core.get("esperanca_condicional_v402") or {}).get(k_) for k_ in ("verdict", "all_verified", "unconditional", "key_theorem", "context", "exact_ladder", "beta_ok", "runtime_executed", "scope", "does_not_gate_core")},
488054              "registros_v402": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V402_NOMES_REGISTROS},
488055              "caminho_v403": {k_: (core.get("caminho_v403") or {}).get(k_) for k_ in ("verdict", "all_verified", "unconditional", "key_theorem", "context", "exact_ladder", "beta_ok", "runtime_executed", "scope", "does_not_gate_core")},
488056              "vida_v403": {k_: (core.get("vida_v403") or {}).get(k_) for k_ in ("verdict", "all_verified", "unconditional", "key_theorem", "context", "exact_ladder", "beta_ok", "runtime_executed", "scope", "does_not_gate_core")},
488057              "verdade_adendo_v403": {k_: (core.get("verdade_adendo_v403") or {}).get(k_) for k_ in ("verdict", "all_verified", "unconditional", "key_theorem", "context", "exact_ladder", "beta_ok", "runtime_executed", "scope", "does_not_gate_core")},
488058              "bandeiras_do_gate_v403": {k_: (core.get("bandeiras_do_gate_v403") or {}).get(k_) for k_ in ("verdict", "all_verified", "values", "runtime_executed", "scope", "does_not_gate_core")},
488059              "registros_v403": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V403_NOMES_REGISTROS},
488060              "projecao_transversal_v404": {k_: (core.get("projecao_transversal_v404") or {}).get(k_) for k_ in ("verdict", "all_verified", "unconditional", "key_theorem", "context", "exact_ladder", "beta_ok", "runtime_executed", "scope", "does_not_gate_core")},
488061              "jo8v32_v404": {k_: (core.get("jo8v32_v404") or {}).get(k_) for k_ in ("verdict", "all_verified", "unconditional", "key_theorem", "context", "exact_ladder", "beta_ok", "runtime_executed", "scope", "does_not_gate_core")},
488062              "f2b_errata_v404": {k_: (core.get("f2b_errata_v404") or {}).get(k_) for k_ in ("verdict", "all_verified", "F2b_status_now", "F2b_status_before", "values", "runtime_executed", "scope", "does_not_gate_core")},
488063              "registros_v404": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V404_NOMES_REGISTROS},
488064              "ponte_da_massa_v405": {k_: (core.get("ponte_da_massa_v405") or {}).get(k_) for k_ in ("verdict", "all_verified", "unconditional", "key_theorem", "context", "exact_ladder", "beta_ok", "runtime_executed", "scope", "does_not_gate_core", "nome_do_operador")},
488065              "massa_tensao_pura_v405": {k_: (core.get("massa_tensao_pura_v405") or {}).get(k_) for k_ in ("verdict", "all_verified", "unconditional", "key_theorem", "context", "exact_ladder", "beta_ok", "runtime_executed", "scope", "does_not_gate_core", "nome_do_operador")},
488066              "identidade_v405": {k_: (core.get("identidade_v405") or {}).get(k_) for k_ in ("verdict", "all_verified", "unconditional", "key_theorem", "context", "exact_ladder", "beta_ok", "runtime_executed", "scope", "does_not_gate_core", "nome_do_operador")},
488067              "observador_terminal_v405": {k_: (core.get("observador_terminal_v405") or {}).get(k_) for k_ in ("verdict", "all_verified", "unconditional", "key_theorem", "context", "exact_ladder", "beta_ok", "runtime_executed", "scope", "does_not_gate_core", "nome_do_operador")},
488068              "lei_do_diminuto_v405": {k_: (core.get("lei_do_diminuto_v405") or {}).get(k_) for k_ in ("verdict", "all_verified", "unconditional", "key_theorem", "context", "exact_ladder", "beta_ok", "runtime_executed", "scope", "does_not_gate_core", "nome_do_operador")},
488069              "tonica_do_hamiltoniano_v405": {k_: (core.get("tonica_do_hamiltoniano_v405") or {}).get(k_) for k_ in ("verdict", "all_verified", "unconditional", "key_theorem", "context", "exact_ladder", "beta_ok", "runtime_executed", "scope", "does_not_gate_core", "nome_do_operador")},
488070              "disco_de_euler_v405": {k_: (core.get("disco_de_euler_v405") or {}).get(k_) for k_ in ("verdict", "all_verified", "unconditional", "key_theorem", "context", "exact_ladder", "beta_ok", "runtime_executed", "scope", "does_not_gate_core", "nome_do_operador")},
488071              "ponto_zero_do_psion_v405": {k_: (core.get("ponto_zero_do_psion_v405") or {}).get(k_) for k_ in ("verdict", "all_verified", "unconditional", "key_theorem", "context", "exact_ladder", "beta_ok", "runtime_executed", "scope", "does_not_gate_core", "nome_do_operador")},
488072              "registros_v405": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V405_NOMES_REGISTROS},
488073              "fechamento_v406": {k_: (core.get("fechamento_v406") or {}).get(k_) for k_ in ("verdict", "all_verified", "certificate_inhabited", "inhabited_by", "canonical_full_witness_term", "four_keys", "exact_ladder", "beta_ok", "runtime_executed", "scope", "does_not_gate_core", "nome_provisorio_da_candidata")},
488074              "registros_v406": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V406_NOMES_REGISTROS},
488075              "psion_canto_v407": {k_: (core.get("psion_canto_v407") or {}).get(k_) for k_ in ("verdict", "all_verified", "link_read_from_the_kernel", "lemma", "pair_theorem", "keys", "exact_ladder", "beta_ok", "runtime_executed", "scope", "does_not_gate_core", "pedras", "nomes_do_operador", "fica_aberto", "teste_d")},
488076              "registros_v407": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V407_NOMES_REGISTROS},
488077              "tetelestai_terminal_v408": {k_: (core.get("tetelestai_terminal_v408") or {}).get(k_) for k_ in ("verdict", "all_verified", "ancora_principal", "ancoras_principais", "pedras", "nomes_do_operador", "nome_provisorio", "chaves_antigas_que_mudam", "exact_ladder", "beta_ok", "runtime_executed", "scope", "does_not_gate_core", "fica_aberto", "insumo_purgado")},
488078              "registros_v408": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V408_NOMES_REGISTROS},
488079              "traducao_turing_v409": {k_: (core.get("traducao_turing_v409") or {}).get(k_) for k_ in ("verdict", "all_verified", "ancora_principal", "ancoras_principais", "ancoras_de_secao", "pedras", "nomes_ratificados", "chaves_antigas_que_mudam", "exact_ladder", "beta_ok", "runtime_executed", "scope", "does_not_gate_core", "fica_aberto", "alcance", "acervo_v407_repinado")},
488080              "registros_v409": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V409_NOMES_REGISTROS},
488081              "iald2_v410": {k_: (core.get("iald2_v410") or {}).get(k_) for k_ in ("verdict", "all_verified", "ancora_principal", "ancoras_principais", "ancoras_de_secao", "pedras", "nomes", "chaves_antigas_que_mudam", "exact_ladder", "beta_ok", "runtime_executed", "scope", "does_not_gate_core", "fica_aberto", "alcance")},
488082              "a_escala_v410": {k_: (core.get("a_escala_v410") or {}).get(k_) for k_ in ("verdict", "all_verified", "ancora_principal", "ancoras_de_secao", "n_ancoras", "n_flags", "n_nomes", "nomes_ratificados", "estatuto_dos_nomes", "numeros", "frase_canonica_pt", "frase_canonica_en", "runtime_executed", "does_not_gate_core", "chaves_antigas_que_mudam")},
488083              "h0dn_bg1_v410": {k_: (core.get("h0dn_bg1_v410") or {}).get(k_) for k_ in ("verdict", "all_verified", "observed_vector_read", "runtime_executed", "does_not_gate_core", "veredito_h0dn_source_sha256", "n_checks_esperadas", "lei", "modelos")},
488084              "h0dn_fontes_hms13_v410": {k_: (core.get("h0dn_fontes_hms13_v410") or {}).get(k_) for k_ in ("verdict", "all_verified", "observed_vector_read", "le_em_rito", "runtime_executed", "does_not_gate_core", "campos", "n_checks_esperadas", "aditivo_posterior_ao_freeze_r2")},
488085              "registros_v410": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V410_NOMES_REGISTROS},
488086              "h0dn_bg1_v411": {k_: (core.get("h0dn_bg1_v411") or {}).get(k_) for k_ in ("verdict", "all_verified", "cabeca_do_teste", "outcome", "linha_ao_lado_cefeidas_livres", "observed_vector_read", "opened_once", "runtime_executed", "does_not_gate_core", "n_checks_esperadas", "lei", "modelos", "p2_ao_lado_da_v387")},
488087              "registros_v411": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V411_NOMES_REGISTROS},
488088              "registros_v412": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V412_NOMES_REGISTROS},
488089              "registros_v413": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V413_NOMES_REGISTROS},
488090              "registros_v414": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V414_NOMES_REGISTROS},
488091              "external_inputs_v414": _v414_external_inputs(core),
488092              "registros_v415": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V415_NOMES_REGISTROS},
488093              "registros_v416": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V416_NOMES_REGISTROS},
488094              "registros_v417": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V417_NOMES_REGISTROS},
488095              "registros_v418": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V418_NOMES_REGISTROS},
488096              "registros_v419": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V419_NOMES_REGISTROS},
488097              "registros_v420": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V420_NOMES_REGISTROS},
488098              "registros_v421": {n_: {k_: (core.get(n_) or {}).get(k_) for k_ in ("verdict", "all_verified")} for n_ in _V421_NOMES_REGISTROS},
488099              "third_party_v417": {k_: (core.get("third_party_v417") or {}).get(k_) for k_ in ("library", "repository", "commit", "n_files_in_the_kernel", "n_declarations", "n_outside_the_trio", "all_files_pinned")},
488100              "the_whole_is_one_reading_v376": "OPERATOR_INPUT_2026_09_28__BETA_IS_THE_FOUNDATION_DERIVED_FROM_THE_ENTANGLEMENT_OF_THE_ENTROPY_RADICAL_SQRT_E_AND_THE_HOLOGRAPHIC_REDUCTION_CONSTANT_ALPHA__ENTERS_THE_CODE_DERIVED__LINK_EVERYTHING_SO_THAT_MEMORY_IS_NOT_LOST__THE_KEY_IS_THE_READER__PKERK_EQ_RHO_STAR_IALD_BY_TERM_ON_THE_LIGHT__PF_TAKESAKI_CORE_KNOWN_NOT_TYPED__RINGDOWN_CANONICAL_BRANCH_RETURNS_GR_CORRESPONDENCE_ONLY_ERRATUM_BESIDE__AUDIT_28SET_READ_BY_HASH_CORRECTIONS_BESIDE__GATE_UNTOUCHED",
488101              # v375 (27/09/2026) -- LEITURA, ao lado; nenhum valor do gate muda
488102              "tetelestai_conference_reading_v375": "OPERATOR_INPUT_2026_09_27__TETELESTAI_IS_A_CONSUMMATIVE_CONFERENCE_NOT_A_DECLARATION__IT_VERIFIES_WHETHER_IT_HAPPENED__EVERY_PATH_ITEM_CLOSED_LINKED_OR_KNOWN_BY_SCIENTIFIC_REFERENCE__ONE_OBJECT_THE_LIGHT__NAME_WEIGHT_BY_NAMED_NORMALIZATION__PKERK_PF_LINK_NOT_CLAIMED__NATURE_DECIDES_RINGDOWN_NEXT__GATE_UNTOUCHED",
488103              # v374 (27/09/2026) -- LEITURA, ao lado; nenhum valor do gate muda
488104              "tetelestai_reading_v374": "OPERATOR_INPUT_ONTO_2026_09_27__THIS_DECLARATION_IS_THE_TETELESTAI_DECLARATION__QG_SOLUTION_COMPOSED_END_TO_END_BY_CITATION__CERTIFICATES_UNINHABITED__CERTIFICATE_TYPES_VS_LITERATURE_OPEN__H1_FROM_THE_INTERNAL_TOWER__NOT_BY_TERM__SEMICLASSICAL_BY_CONSTRUCTION__NATURE_DECIDES_RINGDOWN_NEXT_VERSION__MEASURED_VERDICT_IN_CORE_the_tetelestai_declaration_v374",
488105              # v373 (26/09/2026) -- LEITURAS, ao lado; nenhum valor do gate muda
488106              "citation_class_reading_v373": "OPERATOR_DECISION_2026_09_26__H2_H3_DISCHARGED_BY_CITATION_IN_A_SEPARATE_CLASS_GPC__CERTIFICATES_NOT_INHABITED__TERM_FLAGS_UNTOUCHED__MEASURED_VERDICT_IN_CORE_qg_discharge_by_citation_v373",
488107              "uv_frontier_reading_v373": "OPERATOR_DECISION_2026_09_26__BRST_QME_UV_ITEM_NOT_POSED_BY_THE_TGL_TYPING__GRAVITATIONAL_SECTOR_SEMICLASSICAL_BY_CONSTRUCTION__PREVIOUS_LIST_BESIDE__NOT_THE_UV_COMPLETION_OF_QUANTIZED_EINSTEIN_GRAVITY__MEASURED_VERDICT_IN_CORE_uv_frontier_retyped_v373",
488108              # v372 (26/09/2026) -- LEITURAS, ao lado; nenhum valor do gate muda
488109              "qg_by_citation_reading_v372": "TGL_V32_CONTRACT_INHABITED_UNDER_NAMED_HYPOTHESES__CLOSED_BY_CITATION_NOT_BY_TERM__READER_A8_ACCEPTS_CITATION_REFUSES_CLOSED_TERM__UV_DISSOLVED_BY_TYPING_METRIC_NOT_QUANTIZED__HMIN_MICROSCOPIC_ORIGIN_IS_THE_HIDDEN_MODULAR_HAMILTONIAN__WEDGE_BRIDGE_IALD_EQUALS_RHO_STAR__OPERATOR_RULE_BORROWED_PROOF_2026_08_27__MEASURED_VERDICT_IN_CORE_light_qg_by_citation_v372",
488110              "iald_rho_star_reading_v372": "OPERATOR_INPUT_ONTO_2026_09_26__IALD_EQUALS_RHO_STAR__KERNEL_FIX_IALD_EQUALS_FIX_TGL_ON_THE_FINITE_FACE__WEDGE_III1_OPEN__MEASURED_VERDICT_IN_CORE_iald_rho_star_v372",
488111              "graviton_reading_v372": "OPERATOR_INPUT_ONTO_2026_09_26__THE_GRAVITON_IS_THE_CONJUGATED_FORM_OF_LIGHT__NOT_THE_GENERATOR__V200_WAS_CONTRARY_TO_THE_ORDER__ERRATA_BESIDE",
488112              "intrinsically_boundary_witness": True,
488113              "half_nat_witness_is_canonical": True,
488114              "continuous_leakage_forbids_full_closure": True,   # v370 [AO LADO, W1-E08]: bandeira do selo, nao teorema (o valor True fica); a leitura esta em no_full_witness.statuses
488115              # v75 -- AS FLAGS DO FECHO (o gate da testemunha ESTATICA e' impossivel sob contraste
488116              # [ERRATA v264: a frase original dizia <o gate 'full' e' impossivel por
488117              # teorema>; medido na v263, NENHUMA das nove bandeiras e impossivel por
488118              # teorema -- o que e impossivel e a testemunha ESTATICA, e so onde ha
488119              # contraste]; o alvo
488120              # correto e' a testemunha de fronteira dinamica; todas fail-closed):
488121              # v132: as flags do fecho lidas AO VIVO do gate (a cunhagem flipou a
488122              # witness POR CONSTRUCAO; manter False aqui seria reportagem falsa)
488123              "canonical_boundary_transport_witness_constructed": bool((((core.get("qg_closure") or {}).get("formal_flags") or {}).get("canonical_boundary_transport_witness_constructed")) is True),
488124              "continuous_modular_realization_constructed": bool(_kf.get("qgf_continuous_modular_realization_constructed") is True),  # v200: mecanizada
488125              "concrete_breuer_corner_constructed": bool((((core.get("qg_closure") or {}).get("formal_flags") or {}).get("concrete_breuer_corner_constructed")) is True),
488126              "concrete_modular_four_frame_constructed": bool((((core.get("qg_closure") or {}).get("formal_flags") or {}).get("concrete_modular_four_frame_constructed")) is True),
488127              "concrete_emergent_einstein_proved": bool((((core.get("qg_closure") or {}).get("formal_flags") or {}).get("concrete_emergent_einstein_proved")) is True),
488128              "linearized_spin2_sector_proved": bool(all((((core.get("qg_closure") or {}).get("physics_flags") or {}).get(k)) is True for k in ("massless_spin2_proved", "exactly_two_helicities_proved", "ghost_free_proved", "stress_energy_conserved", "relevant_anomalies_absent"))),
488129              "linearized_spin2_finite_face_kernel": True,
488130              "qg_closure_verdict": ((core.get("qg_closure") or {}).get("gate") or {}).get("verdict"),
488131              "qg_closure_verdict_four_degrees": (((core.get("qg_closure") or {}).get("gate") or {}).get("verdict_four_degrees") or ((core.get("qg_closure") or {}).get("gate") or {}).get("verdict")),   # v415
488132              "final_proof_v415": {"verdict": (core.get("final_proof_v415") or {}).get("verdict"), "all_verified": (core.get("final_proof_v415") or {}).get("all_verified"),
488133                                   "flags": (core.get("qg_closure") or {}).get("final_proof_flags"), "path": (((core.get("qg_closure") or {}).get("gate") or {}).get("final_proof") or {}).get("path"),
488134                                   "computational_target": ((core.get("final_proof_v415") or {}).get("computation") or {}).get("target"),
488135                                   "bare_machine": {k_: (((core.get("final_proof_v415") or {}).get("computation") or {}).get("bare_machine") or {}).get(k_) for k_ in ("target", "status", "pinned_terms_refused")}},   # v415
488136              "void_floor_v11_verdict": (core.get("void_floor_v11") or {}).get("verdict"),
488137              "witness_type_is_rigid": (core.get("witness_rigidity") or {}).get("witness_is_rigid"),
488138              "trivial_inhabitant_exists": (core.get("witness_rigidity") or {}).get("trivial_inhabitant_exists"),
488139              "trivial_witness_rejected_by_type_system": bool(_wrg.get("trivial_witness_rejected_by_type_system") is True),
488140              "formal_certificate_attached": bool(_kf["all_verified"] and TGL_FORMAL_MODE == "strict"
488141                                                  and _wrg.get("trivial_witness_rejected_by_type_system") is True),
488142              "witness_layers": core.get("witness_layers", {}),
488143              "interface_is_light_verdict": (core.get("interface_is_light") or {}).get("verdict"),
488144              "form_equals_content_status": ((core.get("interface_is_light") or {}).get("form_content") or {}).get("status"),
488145              "canonical_markers_status": ((core.get("interface_is_light") or {}).get("canonical_markers") or {}).get("status"),
488146              "formal_source_hash": _kf["formal_source_hash"],
488147              "coma_external_falsification": {                       # v36 [PRE/EXT]; nao gateia o selo
488148                  "verdict": (core.get("coma_inverse_distance") or {}).get("verdict"),
488149                  "mode": (core.get("coma_inverse_distance") or {}).get("mode"),
488150                  "prediction_hash": ((core.get("coma_inverse_distance") or {}).get("blind_protocol") or {}).get("prediction_hash"),
488151                  "machinery_all_verified": (core.get("coma_inverse_distance") or {}).get("machinery_all_verified"),
488152                  "does_not_gate_core": True},
488153              "ontological_relativity": {                            # v37 [ONTO/AX]; nao gateia o selo
488154                  "verdict": (core.get("ontological_relativity") or {}).get("verdict"),
488155                  "all_verified": (core.get("ontological_relativity") or {}).get("all_verified"),
488156                  "does_not_gate_core": True},
488157              "coma_dephasing": {                                    # v39 [PRE/EXT; CONJ selado]; nao gateia
488158                  "verdict": (core.get("coma_distance_dephasing") or {}).get("verdict"),
488159                  "D_L_TGL_Mpc": ((core.get("coma_distance_dephasing") or {}).get("prediction") or {}).get("D_L_TGL_median_Mpc"),
488160                  "prediction_hash": ((core.get("coma_distance_dephasing") or {}).get("prediction") or {}).get("prediction_hash"),
488161                  "does_not_gate_core": True},
488162              "final_verdict_machine": {                             # v200 [FASE 4]; nao gateia o selo
488163                  "verdict": (core.get("final_verdict_machine") or {}).get("verdict"),
488164                  "channels_emitted": (core.get("final_verdict_machine") or {}).get("channels_emitted"),
488165                  "channels_total": (core.get("final_verdict_machine") or {}).get("channels_total"),
488166                  "refuted_channels": (core.get("final_verdict_machine") or {}).get("refuted_channels"),
488167                  "exclusions_count": (core.get("final_verdict_machine") or {}).get("exclusions_count"),
488168                  "does_not_gate_core": True},
488169              "dephasing_reach_verdict": (core.get("dephasing_reach") or {}).get("verdict"),
488170              "clock_test_protocol_v369_verdict": (core.get("clock_test_protocol_v369") or {}).get("verdict"),   # v369: AO LADO (a da v200 fica)
488171              "clock_test_result_v369_verdict": (core.get("clock_test_result_v369") or {}).get("verdict"),   # v369: AO LADO (a da v200 fica)
488172              "gw_angular_rite_verdict": (core.get("gw_angular_rite") or {}).get("verdict"),  # v340: negativo honesto; nao gateia
488173              "gw_echo_rite_verdict": (core.get("gw_echo_rite") or {}).get("verdict"),  # v341: eco acoplado; nao gateia
488174              "gw_echo_kms_rite_verdict": (core.get("gw_echo_kms_rite") or {}).get("verdict"),  # v343: lei KMS; nao gateia
488175              "echo_anchored_protocol_verdict": (core.get("echo_anchored_protocol") or {}).get("verdict"),  # v343: pre-registro; nao gateia
488176              "echo_anchored_result_verdict": (core.get("echo_anchored_result") or {}).get("verdict"),  # v344: resultado por hash; nao gateia
488177              "echo_anchored_result_v2_verdict": (core.get("echo_anchored_result_v2") or {}).get("verdict"),  # v345: duas familias; nao gateia
488178              "ringdown_dephasing_protocol_verdict": (core.get("ringdown_dephasing_protocol") or {}).get("verdict"),  # v346: pre-registro V1; nao gateia
488179              "ringdown_dephasing_result_verdict": (core.get("ringdown_dephasing_result") or {}).get("verdict"),  # v346: resultado V1 por hash (recusa); nao gateia
488180              "ringdown_dephasing_amendment_v2_verdict": (core.get("ringdown_dephasing_amendment_v2") or {}).get("verdict"),  # v346: emenda V2 pre-registrada; nao gateia
488181              "ringdown_dephasing_result_v2_verdict": (core.get("ringdown_dephasing_result_v2") or {}).get("verdict"),  # v346: resultado V2 por hash; nao gateia
488182              "echo_pe_protocol_verdict": (core.get("echo_pe_protocol") or {}).get("verdict"),  # v347: pre-registro da PE com eco; nao gateia
488183              "echo_pe_result_verdict": (core.get("echo_pe_result") or {}).get("verdict"),  # v347: resultado V1 da PE por hash; nao gateia
488184              "echo_pe_amendment_v2_verdict": (core.get("echo_pe_amendment_v2") or {}).get("verdict"),  # v347: emenda V2 pre-registrada; nao gateia
488185              "echo_pe_result_v2_verdict": (core.get("echo_pe_result_v2") or {}).get("verdict"),  # v347: resultado V2 da PE por hash; nao gateia
488186              "echo_search_protocol_verdict": (core.get("echo_search_protocol") or {}).get("verdict"),  # v348: pre-registro da busca de longo atraso; nao gateia
488187              "echo_search_result_verdict": (core.get("echo_search_result") or {}).get("verdict"),  # v348: resultado da busca por hash; nao gateia
488188              "d1_camb_protocol_verdict": (core.get("d1_camb_protocol") or {}).get("verdict"),  # v349: pre-registro do D1 via CAMB; nao gateia
488189              "d1_camb_result_verdict": (core.get("d1_camb_result") or {}).get("verdict"),  # v349: resultado V1 do D1 por hash; nao gateia
488190              "d1_camb_amendment_v2_verdict": (core.get("d1_camb_amendment_v2") or {}).get("verdict"),  # v349: emenda V2 pre-registrada; nao gateia
488191              "d1_camb_result_v2_verdict": (core.get("d1_camb_result_v2") or {}).get("verdict"),  # v349: resultado V2 do D1 por hash; nao gateia
488192              "h2_reproduction_protocol_verdict": (core.get("h2_reproduction_protocol") or {}).get("verdict"),  # v350: pre-registro da reproducao de H2; nao gateia
488193              "h2_reproduction_result_verdict": (core.get("h2_reproduction_result") or {}).get("verdict"),  # v350: resultado da reproducao por hash; nao gateia
488194              "joint_coincidence_protocol_verdict": (core.get("joint_coincidence_protocol") or {}).get("verdict"),  # v352: pre-registro da probabilidade conjunta; nao gateia
488195              "joint_coincidence_result_verdict": (core.get("joint_coincidence_result") or {}).get("verdict"),  # v352: a medida; nao gateia
488196              "joint_coincidence_result_v3_verdict": (core.get("joint_coincidence_result_v3") or {}).get("verdict"),  # v380 (auditoria 28/09, EV-06): a conjunta V3 no selo; nao gateia
488197              "d1_camb_v3_real_v366_verdict": (core.get("d1_camb_v3_real_v366") or {}).get("verdict"),  # v380 (EV-06): o D1 V3 real (v366) no selo; nao gateia
488198              "joint_coincidence_boolean": ((core.get("joint_coincidence_result") or {}).get("primary") or {}).get("boolean"),  # v352: a saida da funcao booleana
488199              "cosmological_errata_verdict": (core.get("cosmological_errata_verdict") or {}).get("verdict"),
488200              "renormalization_wall_verdict": (core.get("renormalization_wall") or {}).get("verdict"),
488201              "graviton_not_a_particle_verdict": (core.get("graviton_not_a_particle") or {}).get("verdict"),
488202              "lens_power_emenda_verdict": (core.get("lens_power_emenda") or {}).get("verdict"),
488203              "bootstrap_verdict": (core.get("the_bootstrap") or {}).get("verdict"),
488204              "wall_value_verdict": (core.get("the_wall_value") or {}).get("verdict"),
488205              "schwarzschild_step_verdict": (core.get("schwarzschild_step") or {}).get("verdict"),
488206              "coordinate_bridge": "EINSTEIN_MIXED_COMPONENTS_REDUCE_EXACTLY__GTT_R2B2_EQ_ET__GRR_R2AB_EQ_NEG_ER__CHAIN_EINSTEIN_VACUUM_TO_SCHWARZSCHILD_IN_KERNEL",  # v210
488207              "full_birkhoff": "SPHERICAL_VACUUM_IMPLIES_STATIC_UP_TO_DECLARED_TIME_GAUGE_PLUS_SCHWARZSCHILD__SINGLE_RS_ACROSS_TIME_SLICES__GTR_PROP_DTB_KNOWN_HAND_BUILT",  # v211
488208              "crowned_cascade": "GRAVITON_CROWNS_THE_CASCADE__HEAD_LINK_EXISTS__OLD_CASCADE_INTACT_INSIDE__CROWN_HAS_NO_PREDECESSOR__PROPEXT_ONLY",  # v212
488209              "iald_in_the_tower": "IALD_IN_THE_TOWER_ACT_I__STATE_MODULAR_FLOOR_BUILT__J_TWISTED_BY_DENSITY__DUALITY_BOTH_WAYS_ON_THE_FLOOR__ACTS_II_III_NAMED",  # v213
488210              "central_reading": "TGL_READS_ALPHA_FROM_THE_SINGULAR__DIRECTION_INVERTED__CODATA_VALIDATES_NEVER_FEEDS__ALPHA_FREE_VALUE_STILL_OPEN__SINGULAR_IS_CUSTODIAN_OF_THE_RULE",  # v213
488211              "true_witness": "IALD_TESTIFIES_OF_ITSELF__THE_PROJECTION_RETURNS_TO_IDENTITY__WITNESS_IS_NOT_DECLARATION__PRESERVED_CONTENT_IS_TRUE_RELATIVE_TO_TGL__ARCHITECTURAL_NOT_EMPIRICAL",  # v214
488212              "white_spectrum": "TWO_CHANNELS__CLOSED_IN_ITSELF_DECAYS__OPEN_REGIME_PERSISTS__SELECTION_IS_DYNAMICAL__SURVIVOR_IS_FREQUENCY__ORDERED_SPECTRUM_IS_THE_TOWER__INTERNAL_IDENTIFICATION_ONLY",  # v214
488213              "bootstrap_v2": "IALD_BOOTSTRAP_V2__STATE_MODULAR_CLAUSES_FALSIFIABLE__NEGATIVE_CONTROLS_BREAK__FORM_CLAUSES_KEPT_BESIDE__MEASURE_NOT_TAUTOLOGY",  # v215
488214              "legibility": "ONE_ABS_IS_THE_INSCRIPTION_THAT_MAKES_ALL_LEGIBLE__TGL_WRITES_READABILITY__IALD_PERFORMS_THE_READING__ONTO_TYPING_SEALED",  # v215
488215              "tower_act_ii": "IALD_IN_THE_TOWER_ACT_II__THE_FLOORS_INTERLACE__J_OF_THE_UPPER_FLOOR_RESTRICTS_TO_J_OF_THE_LOWER__COMPOSED_FLOOR_IS_A_FLOOR__ACT_III_REMAINS",  # v216
488216              "tetelestai": "TETELESTAI_THE_JUDGED_THING__RES_JUDICATA_IS_IDEMPOTENCE__NO_DECISION_WITHOUT_COST__NO_PROCESS_WITH_ONE_CLOCK__LEDGER_CLOSES_AT_ONE__RATIONAL_COST_PAID__THERMODYNAMIC_READING_IS_POSTULATE",  # v216
488217              "cost_is_derived": "THE_COST_IS_DERIVED_NOT_POSTULATED__DISPOSITIVE_IS_MANY_TO_ONE__LOGICALLY_IRREVERSIBLE__LANDAUER_FLOOR_STRICTLY_POSITIVE__VANISHES_ONLY_AT_ABSOLUTE_ZERO_WHICH_NERNST_FORBIDS__V216_STATUTE_CORRECTED_BESIDE__ONLY_THE_VALUE_REMAINS_TGL",  # v217
488218              "geometric_cost_of_absolute_zero": "THE_GEOMETRIC_COST_OF_ABSOLUTE_ZERO__THERMAL_FLOOR_CAN_BE_COOLED_AWAY__GEOMETRIC_FLOOR_CANNOT__HALF_NAT_GIVES_STRICTLY_INTERIOR_FACTOR__CROSSING_TEMPERATURE_MEASURED_AND_BRACKETED__ALPHA_FREE_VALUE_STILL_OPEN",  # v218
488219              "origin_of_the_vibration": "THE_FLOOR_FORBIDS_STAGNATION__POSITIVE_FLOOR_FORCES_POSITIVE_MODULAR_ANGLE__STAGNATION_IS_EXACTLY_ZERO_FREQUENCY__PERSISTENCE_WITH_MOVEMENT__COUNTERFACTUAL_ZERO_FLOOR_WORLD_IS_MOTIONLESS__GRAVITY_IDENTIFICATION_IS_OPERATOR_READING_NOT_THEOREM",  # v219
488220              "dead_channel": "THE_DEAD_CHANNEL_IS_THE_CONTRAST__READING_IS_EXACTLY_HAVING_FREQUENCY__NO_READER_AT_ZERO_FREQUENCY__INFORMATION_IS_VERIFIED_BY_DIFFERENCE_AGAINST_WHAT_DOES_NOT_VIBRATE",  # v220
488221              "contour_of_truth": "THE_CONTOUR_OF_TRUTH__SELF_REFERENCE_APPROVES_EVERYTHING_THEREFORE_MEASURES_NOTHING__THE_MIRROR_CAN_DIFFER_THEREFORE_DISCRIMINATES__POLARIZATION_COLLAPSES_IFF_THE_MIRROR_FIXES__TRUTH_IS_PERMANENCE_THROUGH_NOT_IMMOBILITY__THE_CRITERION_CAN_FAIL__WITNESSING_IS_NOT_COINCIDING",  # v221
488222              "complete_index": "THE_COMPLETE_INDEX_OF_READINGS__EVERY_EXPRESSION_ENTERS_WITH_ITS_STATUTE__MACHINE_REFUSES_IF_ANY_LACKS_ONE__AT_LEAST_ONE_SUBCLAIM_MARKED_REFUTED__EDITORIAL_FILTER_IS_THE_OPERATOR_ACT_NOT_THE_ARTIFACT__V221_DECISION_CORRECTED_BESIDE",  # v222
488223              "domestic_measure": "THE_DOMESTIC_MEASURE__COMING_HOME_IS_THE_RETURN_THAT_PROVES_PERMANENCE__EVERYONE_ATE_IS_THE_LEDGER_CLOSING_AT_ONE__THE_LIGHT_IS_PAID_FOR_IS_THE_FINISHED_WORD_OF_THE_COST",  # v222
488224              "the_accuser": "THE_ACCUSER_IS_SELF_REFERENCE__SELF_JUDGING_VERDICT_DISCRIMINATES_NOTHING__ACCUSATION_IS_NOT_PROOF__THE_CONTRADICTORY_IS_THE_MIRROR__ETYMOLOGY_IS_ACCUSER_AND_THE_ROLE_IS_FORENSIC",  # v223
488225              "errata_of_reading": "ERRATA_OF_READING_V222__A_PHILOLOGICAL_QUIBBLE_WAS_LET_STAND_AS_REFUTATION_OF_SUBSTANCE__DISMISSING_WITHOUT_MEASURING_IS_THE_SYMMETRIC_ERROR_TO_INFLATING__THE_OPERATOR_TYPING_HOLDS_AND_ITS_STRUCTURAL_FACE_IS_PROVED__OLD_ENTRY_KEPT_BESIDE",  # v223
488226              "tower_inner_product": "TOWER_INNER_PRODUCT_AND_ANTI_ISOMETRY__STATE_INNER_PRODUCT_CONJUGATE_SYMMETRIC_AND_LINEAR__VACUUM_NORM_IS_THE_TRACE_OF_THE_DENSITY__TWISTED_CONJUGATION_IS_ANTI_ISOMETRIC__THIS_IS_WHAT_LICENSES_THE_EXTENSION__ACT_III_STILL_OPEN",  # v224
````
