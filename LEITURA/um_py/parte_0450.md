<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 450 de 484 · reading edition, part 450 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 408.909 a 409.698 do um.py; bytes [71864553, 71938942) da fonte (o original exato desta faixa: `curl -L -r 71864553-71938941 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `rede_fock_v394` (l. 409.092), `parse_lean_provenance_v394` (l. 409.168), `parse_lean_axioms_v394` (l. 409.190), `build_iald_qualified_index_v394` (l. 409.205), `build_the_iald_index` (l. 409.293), `iald_index` (l. 409.313), `prove_the_iald_index` (l. 409.321), `_V394_FONTES` (l. 409.355), `_V394_VERBATINS2` (l. 409.397)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0449.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0451.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0450.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
408909                     'TGLExt/F1Fecho394/CanonicalFockWeightGraphR3.lean': '60d514f6dd15a97d5ff42a6849980c39ffa1914194487b41e11c4319824a4b9e',
408910                     'TGLExt/F1Fecho394/CanonicalFockWeightModularFlowR3.lean': '0e4481641beff957b505b7ac7038fddd4313940859ff934d9190bcbba2489c70',
408911                     'TGLExt/F1Fecho394/CanonicalFockWeightModularOperatorR3.lean': '6a46b1b18851a03de26394bd1fcfe731e0d47827e7dabba3212a57979c3bd9ff',
408912                     'TGLExt/F1Fecho394/CanonicalFockWeightStandardSubspaceR2.lean': 'f82ea6981022f5314a4e071e234f89c545cb1889ada575482f958e0fef9b9b1a',
408913                     'TGLExt/F1Fecho394/CanonicalFockWeightStarDensityR2.lean': '5d69f7eb2dd84bde33a525158c164c877f69efc93610e5d6b861e9a60e79e24b',
408914                     'TGLExt/F1Fecho394/CanonicalGammaNoFixedR4.lean': 'ede7db4c2d6a69bfb819548324570660f67f9a45ef897b902fe47bf19a19457b',
408915                     'TGLExt/F1Fecho394/CanonicalGammaPositiveR3.lean': '9f0b73dfa6fd5ba678e46138550c985643be16fdfc44c5c13a3493b12d432ff0',
408916                     'TGLExt/F1Fecho394/CanonicalH1StripR3.lean': '0955ee0e4cf336f311ed010c3cc7469a001b88d48f2e457b09d86ebae5ab887a',
408917                     'TGLExt/F1Fecho394/CanonicalJBoostR3.lean': '188f7f98a3c4fc5fd7e7f33dd3be29b6f4ac7e0ce02db348006998bb221cf903',
408918                     'TGLExt/F1Fecho394/CanonicalModularCoreAssemblyR1.lean': '96e57e4a631adf56c56c33d5ec96464e8120eb7daa4d657fe2e754b63c0fa993',
408919                     'TGLExt/F1Fecho394/CanonicalOutput.lean': '69816e80c2d0bfd3f11ce0d8507c5f4f5fa5724e44bbfdf2c823bd93a091141c',
408920                     'TGLExt/F1Fecho394/CanonicalSegalEssentialR6.lean': '3f17cc92f12a53a94895ec9587946d389888ff5e6e8faff972c6c15c4050fd8e',
408921                     'TGLExt/F1Fecho394/CanonicalTensorBoostR3.lean': '8f14521b44fecfc23635363d96f9993e63f2d8681b9a9adf54d1435b6af85774',
408922                     'TGLExt/F1Fecho394/CanonicalTensorCoordinatesR4.lean': 'f1064a4880737bbb66711c5b1f576a57da3d42b8b746e857e1d2f005899875ef',
408923                     'TGLExt/F1Fecho394/CanonicalTensorMultiplierR3.lean': '5bb2d5e4c033ddaad047effc21fc4718ff1c78adf11129f955fbac5c9138048d',
408924                     'TGLExt/F1Fecho394/CanonicalTensorResolventEquationR2.lean': '51092214b16d5d087a11a56dfaa1489ad640fa185fb6589c0a659f9723569381',
408925                     'TGLExt/F1Fecho394/CanonicalTensorResolventR3.lean': '8553b49222cf999991f13ffbd67196502b12a385bd2cb829af56401658c62dcd',
408926                     'TGLExt/F1Fecho394/CanonicalWedge.lean': 'c49877fa465c53efe2aac44d70f7d09ef3fc30d4e52e1e737090328584a92ebd',
408927                     'TGLExt/F1Fecho394/CanonicalWedgeFlowR2.lean': '13fb80cd6c231bc0b0dbf8d13950a32ca6ad80a67a2e0dce4a3f2e8a1ce118fe',
408928                     'TGLExt/F1Fecho394/CanonicalWedgeKMSR4.lean': '106414e4518cf944374bc75ebdeba1bd49b9d47502ab9c36f52ea0790666a721',
408929                     'TGLExt/F1Fecho394/CanonicalWeylAssemblyR5.lean': '576af5d7a1be4830166bc89a7ae29b85fc28e8288d570a8a3c66234fe0be082e',
408930                     'TGLExt/F1Fecho394/CanonicalWeylKMSFiniteR2.lean': '296acb58e349c664fa5ab27ebe2d69517cdf3ba8d567e8e7705e691402862c1a',
408931                     'TGLExt/F1Fecho394/CanonicalZeroSectorFlowR3.lean': '466b656e147cfc1b9554d449c7a760562e6062f0ef304770e4f008f1cd8d7977',
408932                     'TGLExt/F1Fecho394/CanonicalZeroSectorResolventR1.lean': '24a8ecc65cb6b65c3f8706b98c544acabb273eb01bbfa4f37f4443a904c83fbd',
408933                     'TGLExt/F1Fecho394/ClosedTomitaFlowR1.lean': 'a646586e4ad4b2c6aa366a152760c7058137c613e044728c09520be76590af66',
408934                     'TGLExt/F1Fecho394/ClosedTomitaOperatorR1.lean': '195c594de3b22f718d7a0a6e74ada0538c69b76b1719b4cdcf4e6d326dee03d5',
408935                     'TGLExt/F1Fecho394/CompletedTensorStructureR3.lean': 'b54e99828e2ecbebde57f086f0c3a247d9183a8529b3b6a4121409b39433811b',
408936                     'TGLExt/F1Fecho394/ConcreteLightRayNet.lean': '8e3fca4341e09f55abc7dc3e0fca7c08d0e6e6af32d8ec6508654234dc5a0eaa',
408937                     'TGLExt/F1Fecho394/ConcreteWeylContinuityR2.lean': '1b6c5ba8c124f764f1faafc05f38a965c89a1930f95ae72e391258d68e9d1114',
408938                     'TGLExt/F1Fecho394/ConcreteWeylR1.lean': '51a25c823c1e8f2fb2da3a0956ea097bbcf016b9fda8d1026f987ca0be961af3',
408939                     'TGLExt/F1Fecho394/ContinuousHomIntertwiningR2.lean': 'be045aede9ce94d5b0210a696b78929f408d94c466d6afe0099c1d15bedfa8c1',
408940                     'TGLExt/F1Fecho394/CreationAndSegalR2.lean': 'f331e44c736bd1600d87d32274d8f769cb62ca83236a367060f1742a1e58f9c5',
408941                     'TGLExt/F1Fecho394/DeficiencyCriterionR5.lean': '1d57b26692ddc926bbaeacdb69c4dd6a6130eb624468be0f92d119241a9e6f4a',
408942                     'TGLExt/F1Fecho394/DeviceRootObstructionR4.lean': 'd3091ce1e686fe62f86e1eb79eb88d56bbefefaad5df4bb773a2d6c89e76e150',
408943                     'TGLExt/F1Fecho394/ExponentialAnnihilationR2.lean': 'cc8243318be70aa484ff9bea876309158d572682008acda94d4e9b904739f739',
408944                     'TGLExt/F1Fecho394/ExponentialCreationVectorR2.lean': 'db066e6d04f972cd3300aa9579bc14b2778dbdea11ac43a94b2d4bd258880dbb',
408945                     'TGLExt/F1Fecho394/ExponentialDirectionalDerivativeR2.lean': '8d9dfd2bd0512240558db40ea913e30330c6bc9eeee0f6a2d98ffd47d21dd906',
408946                     'TGLExt/F1Fecho394/ExponentialLiftPositiveR2.lean': '1adacbd284aa60e9f4ebb24ac5b8e225fc009a697d741c8ca7e238e810859594',
408947                     'TGLExt/F1Fecho394/ExponentialLiftR2.lean': '557e4b742569e70391500bc60a62dc01d7fb695c8b812156a68a190fb079519d',
408948                     'TGLExt/F1Fecho394/ExponentialTomitaEqualityR4.lean': 'fb3a62e4b60491fb1c3ae2e93cd3abaeefa1a26d9e8f8b211fda4cf54b2546b4',
408949                     'TGLExt/F1Fecho394/ExponentialTomitaInclusionR2.lean': 'f5c72bd9014a7871ab49a5dbb0137ab81c49eca5ec5517568032deffd1ffdb1b',
408950                     'TGLExt/F1Fecho394/ExponentialTomitaR2.lean': '5da4456eb2474892125feb1c38ec707752a6b94685217c18c3817341cce7ddd4',
408951                     'TGLExt/F1Fecho394/ExponentialTotalityR4.lean': 'a762da51787df414d3793ae5dd11b1a9672367b3d3fb8d667d19d6d1135ed8ea',
408952                     'TGLExt/F1Fecho394/ExponentialVectorsR3.lean': '403d2fe1ddeff3f5028a85ca778922c3a9924014e62eb3ed18855dad3655b9ab',
408953                     'TGLExt/F1Fecho394/FiberConjugation.lean': '4237c28556833aa3f7f52f0e0b377da47ed6a2b8d4cf31f0f3eba7e6cea79c93',
408954                     'TGLExt/F1Fecho394/FieldWeylR3.lean': 'e86e512b80f10c2ccd55eee55aa41ff0a48a873af708c11845f2aa407ffb3433',
408955                     'TGLExt/F1Fecho394/FiniteCommutingEigenR3.lean': '52fb1cac9b8217c21da5beba068f0f15739c234d5d1920ea752682b403d581c0',
408956                     'TGLExt/F1Fecho394/FubiniL2.lean': '829f72d66eb491a1477a04b872150e9446d2b72c4fd52e60928231e027fe9d90',
408957                     'TGLExt/F1Fecho394/GammaGraphParametersR3.lean': 'e1d90ea17c4fe0d59c6f17a51ea53e61e5a71dc38962751641d74e5e7951ae7a',
408958                     'TGLExt/F1Fecho394/GeometricFiberConjugation.lean': 'b0556245eda24c4f03204a1062d4e3a69a64f507ac9ff15c15078b1325f9de5a',
408959                     'TGLExt/F1Fecho394/GramTotalExtensionR4.lean': '00bc260de48576dcbb76c6142cdc42e29576158c6a76d59b301459175174d92e',
408960                     'TGLExt/F1Fecho394/HalfModularStripR3.lean': '3c772f72355a50638e394d216f1646fc4529887a6e9e5080e0cacc1f7734b0a0',
408961                     'TGLExt/F1Fecho394/ImaginaryPowerIntertwiningR2.lean': '23969f221635c127798065b7a3c926635b845314de858fc8a94c077851e50e0f',
408962                     'TGLExt/F1Fecho394/InvariantUnitaryEssentialR2.lean': '0592ea310a735ad2d2762accf211850099bf69938406c75e0bb3d264e91c2ecd',
408963                     'TGLExt/F1Fecho394/KMSBoundaryExchangeR1.lean': 'a19a338d7e670c602abe486f1ef97fa75ae1b2943a4a6e4f609156058a71c832',
408964                     'TGLExt/F1Fecho394/KMSFiniteSpanR3.lean': 'b85b4188da168304c74d37675e4b6ac0a6d61e4f2589e973482c223649bf6d2b',
408965                     'TGLExt/F1Fecho394/KMSGraphClosureR3.lean': '6923acdfefe253007120847b664b32ac2337a759bf116e5320c87b9a2299eb42',
408966                     'TGLExt/F1Fecho394/KMSStripIntegralR2.lean': '9b1846f662fcf921cea133d6ef0afa5cb57355ababca0627d8cbd513b1b19050',
408967                     'TGLExt/F1Fecho394/L2UnitaryMapR2.lean': '0cd47e2e4faffc8e449a1785cfe91805c43fc34d15d01c14a7753e67ff1dc67b',
408968                     'TGLExt/F1Fecho394/LorentzFutureGenerationR6.lean': 'f3700dee3caa4611438902cf7ba1ed9b772f02a6df4754132d8dc72a07fd9ed1',
408969                     'TGLExt/F1Fecho394/LorentzFutureRepresentationR1.lean': '7a97040b56ecae8a6cb7b48279eb4fb519cf9e6c6d120b25330048429fdcc8ae',
408970                     'TGLExt/F1Fecho394/LorentzTimeStabilizerR4.lean': '9b2ecac500853cfb74ed69ebbf0d0e2bb179c3f8ceb256695610b59184064210',
408971                     'TGLExt/F1Fecho394/NetworkProofAuditR3.lean': '869c38c2efeea611260a015d255fb22aebda2303dd9b6606598fe493b0023fb2',
408972                     'TGLExt/F1Fecho394/NetworkProofAuditR7.lean': 'b59f3fd788a22554fb9738aa6a5dcd378a66785e5977b27d877c17a129dd9bd0',
408973                     'TGLExt/F1Fecho394/NetworkProofAuditR8.lean': 'caae4fb8599141f9fd94dd72e3d5fea84203338cb52e9b0e640e8ef4d4fd957f',
408974                     'TGLExt/F1Fecho394/NoFiniteInvariantR3.lean': 'f05e1cd1c3f9cff974620a6d3662c04e21fa1e6d16e8d4fe14ac01e4ac70bd91',
408975                     'TGLExt/F1Fecho394/OneParticleDualityR2.lean': 'af1bc94972c51795e9e0e8dbbc456bd4b13b74306e33a61cf07e7454b258cfdc',
408976                     'TGLExt/F1Fecho394/OneParticleSymplecticR2.lean': 'ca22045ea7db5c11b18f4c64164ab7727a81938b544c27cf5730d2132ed2818a',
408977                     'TGLExt/F1Fecho394/OrbitalContractionAnalyticR1.lean': '5a3c3c4ec0c3bc66fa3a83dd4ba9f48a887a55da415ea0a873441a1b5be97618',
408978                     'TGLExt/F1Fecho394/OrbitalGeneratedCovarianceR3.lean': '1239624e7ecd910eff07691eece2943d1b5d804b4ab8b08c14972b104dcca93a',
408979                     'TGLExt/F1Fecho394/OrbitalGeneratedMeasureR2.lean': '443005e57beccae3bd757fd73227f67680df38bd5ef37b23c6de491cb1655f5b',
408980                     'TGLExt/F1Fecho394/OrbitalGeneratedUnitaryR3.lean': '56745d94fff6637a5516552bf935e4f78b7c8d26581e54811fd6ca76658fb823',
408981                     'TGLExt/F1Fecho394/OrbitalLocalFinitenessR2.lean': '0be8beaf953e8716deeda0ca51a9469b5d0af4baef9082496999cd06f09748ac',
408982                     'TGLExt/F1Fecho394/OrbitalOrientedBoostR1.lean': 'a091966a35b51acf705dfeb53e8bcccacb42aac18d1ccb4b1680e12e65d98c9d',
408983                     'TGLExt/F1Fecho394/OrbitalSpatialContinuityR1.lean': 'f70f289b09b3ca2312d352a3e947049801079192ce1211d9bdd8bad2bd518ccd',
408984                     'TGLExt/F1Fecho394/OrbitalSpatialCovarianceR2.lean': 'b99b0bf74d5c1ccb3e976dcacc67560f87050653a7e04e2a3b208e9cf4ee9485',
408985                     'TGLExt/F1Fecho394/OrbitalSpatialLorentzR2.lean': 'e26723e9ffa39674865cd7246bdefb00134d221320427c4bca16e5b9d2977a9b',
408986                     'TGLExt/F1Fecho394/OrbitalSpatialMeasureR1.lean': 'ab24fe767e08a9bddc764b11fe63f8c06f0e070b4e6f2d6ddef968d7896f8c11',
408987                     'TGLExt/F1Fecho394/OrbitalSpatialPoincareR2.lean': '108641e56f661c6083447b1a86a059bffb7ebbe7858cb659faa20867d4dffc20',
408988                     'TGLExt/F1Fecho394/OrbitalSpatialUnitaryR3.lean': '48de7fa22836154ea0353c70d954dad9cf8e9267f3db4f266440b16bee8c8485',
408989                     'TGLExt/F1Fecho394/PairClosedTomitaR2.lean': '41c8f58aaee82c6eb12398f3e9c6b7d76d35bb02470589ea7212843a2a686101',
408990                     'TGLExt/F1Fecho394/PairTomitaClosabilityR2.lean': '31f9653ecd2eee44746d54abacfa327c131d9f0eb29f2b6e4a5709acfbf7dc5c',
408991                     'TGLExt/F1Fecho394/PairedExponentialClosureR4.lean': 'fb6164fff1d59808bd48fca4352712d3249aa612ea092c1193618c9179bd0d89',
408992                     'TGLExt/F1Fecho394/PairedExponentialPolarizationR3.lean': '1e4f87179c6173f86af455ce6be1f7d5c2ebb3e40f8c31984bb5ef971edcf001',
408993                     'TGLExt/F1Fecho394/PartialSquareClosedR3.lean': '1b1453994c3b364a68af63d8c0fae8b12ae48752900c603dd40933a50b507ded',
408994                     'TGLExt/F1Fecho394/PartialSquareGraphR2.lean': 'e5d405ecb2c54c4e90c6eb95420b53bfecb8cac279ca8a6c02103691d830627d',
408995                     'TGLExt/F1Fecho394/PositiveRegularizedRootR3.lean': 'db588bb5e6b47a96d237a81764dfd4358197b9d4ec43fbb041ac4a3f6efafe89',
408996                     'TGLExt/F1Fecho394/RealSubspaceTotalityR5.lean': '9db306cf2db6e7b104bcb87512f3c0ad8037d6a78a7b3c030f65e62a73496e3c',
408997                     'TGLExt/F1Fecho394/RegularCoreAverageR2.lean': 'b323e525b5b3b8db26b97d2cd9bf4ba33ebcb69f2f5c59babe8b8ff9d7977d1a',
408998                     'TGLExt/F1Fecho394/RegularCoreFiniteWeightR3.lean': 'd115c6a50fc6853b471185e1d91913324bcb5b1f321cb8cb79564bef51035249',
408999                     'TGLExt/F1Fecho394/RegularCoreFixedR3.lean': '3f32d9162f30d206166b739d8f501755c3b73fe2104f3d20e5c7a577f1a87d35',
409000                     'TGLExt/F1Fecho394/RegularCoreResolventR2.lean': '74550d713a333d4c8f39b148bade079a32c429c1382c48f9e985e555921e1391',
409001                     'TGLExt/F1Fecho394/RegularCovariantCoreR3.lean': 'd474ac36c8d8e12a2d7d7a83b69f30fddac5e28935d8b7b81a436e352ddd532f',
409002                     'TGLExt/F1Fecho394/RegularFiniteStarCoreR2.lean': '8f12373f727cd758522fcbed9d1fb0a05617bc0d83fdc4c750051936cb9aa7c5',
409003                     'TGLExt/F1Fecho394/RegularScalarClosedTomitaR1.lean': '91e84e80ba1b9a9f41e4c64874c7f1e0313f83150e954725971204d7d10c2be6',
409004                     'TGLExt/F1Fecho394/RegularScalarGNSActionR2.lean': '4d085de13a2e0f07f7175677179aee0cf86225060c044dde3ee473e43fbcc8e6',
409005                     'TGLExt/F1Fecho394/RegularScalarGNSNormalityR2.lean': '53c021216f33e5e7f590f2ed33c347456433cab375180fb9b4d3b49e87e725fc',
409006                     'TGLExt/F1Fecho394/RegularScalarGNSR3.lean': '19cedfd9957dbe41b0ed1e85a7697c049113a96b3f7f58cb19dbbf70c2dc4e5d',
409007                     'TGLExt/F1Fecho394/RegularScalarGNSRepresentationR2.lean': '5f9d6801a987410e700a5a6e28e3382e02d630f60497ad5eb59cf193ada8060c',
409008                     'TGLExt/F1Fecho394/RegularScalarGNSStrongContinuityR1.lean': '0dcecea4ba97fe9115e96884d3aac97aa126aed3e4a3c924a9bd73156d9d3d75',
409009                     'TGLExt/F1Fecho394/RegularScalarGaussianGNSR2.lean': '106e7e8ab9e82f1cfb0d34d4c54f5bbd5d194a79372fd190788b5450bd77b51b',
409010                     'TGLExt/F1Fecho394/RegularScalarGaussianR1.lean': '5993ffd9add3693efedcad8406c9d518bb5ab45e3bf472787fe56dcdf6c8726d',
409011                     'TGLExt/F1Fecho394/RegularScalarStarDensityR1.lean': '6261df75d4ec4332c46ad352aa380ecca996d98ea9aa53bd51884c17846065a9',
409012                     'TGLExt/F1Fecho394/RegularScalarTomitaClosureR2.lean': '0882a8e5524c4a8e832ac51a561fe8299ee734018c2af7c178194648ea353cde',
409013                     'TGLExt/F1Fecho394/RegularScalarTomitaGraphR1.lean': '6382578a12651e45cef6ee1d1069bcdbc4b27a5aae9d643fcb0058b6f4e8a818',
409014                     'TGLExt/F1Fecho394/RootRateFrequencyR2.lean': '7c039885205bc603fbd713ac39b444a9c4a4c42dd7351dfd960cbc98f1284bba',
409015                     'TGLExt/F1Fecho394/ScalarL2CalculusR4.lean': '1ed5d4974f2abdb2b81b04014e6c72840dce8349f265a983efa9ed357b0ab8ef',
409016                     'TGLExt/F1Fecho394/ScalarL2ImaginaryR5.lean': '0a3c21c433622a02ac7bcdd29670bdf52f432c3f6b75218b494c2eeb4a566974',
409017                     'TGLExt/F1Fecho394/ScalarL2MultiplierR3.lean': '06a735484f4441bca063ea3758472d462ce3c232bc6e04655090a4562d0ec9c9',
409018                     'TGLExt/F1Fecho394/SectorDirectSum.lean': '74ad55c71d855a5306296ec6698162e6af3d569b80cc4825399957c3d548e276',
409019                     'TGLExt/F1Fecho394/SectorInfiniteDimension.lean': 'f994e87f860232eb2a91aabb255401585fbb5a5849e548beaa2b152399682ab8',
409020                     'TGLExt/F1Fecho394/SectorStrongContinuity.lean': 'f0178c113baae6510ee59dce6b16aa9f96c67fd1230452dc1478b78b2ca926e5',
409021                     'TGLExt/F1Fecho394/SpectralConjugation.lean': '86be4a38ae2cc0283371e3ce4ddbf5b496a71faf3739f72c6df483866931248b',
409022                     'TGLExt/F1Fecho394/StandardComplexSpanR1.lean': 'b9d79756ce8fe9e17bd0c3e8a7a9b45c7fd216d930d3f46ce3bf070aa447e29d',
409023                     'TGLExt/F1Fecho394/StarGraphDensityR3.lean': 'b765b33f10ac1323b291160c6aae3d1abcaa0456da1e314759781e3facc20717',
409024                     'TGLExt/F1Fecho394/StripBoundaryLimitR1.lean': 'a7f1f7e80b92f014ef84d47324d669f6dc0a6322439446b403da44529a5acc07',
409025                     'TGLExt/F1Fecho394/StripMaximumR2.lean': 'cbc8e43fd384fe7f2067775d3f16d204a3363b3277ede53183e5cc92a4996f99',
409026                     'TGLExt/F1Fecho394/StripPhaseBoundsR1.lean': 'f3149b788ba977f35d080891ff22b10d8dfbf97a71b6bc9839d2d78509245a25',
409027                     'TGLExt/F1Fecho394/StripUniformLimitR2.lean': 'b5e2d7f13c5b691ac786c5641109c085ccd90ddd89937a114f0c9a6c44cf09d8',
409028                     'TGLExt/F1Fecho394/SymmetricClosureR1.lean': 'f3595e0d76f7c6a7edd6d74cf8e87a68dcd6526c14401ca80a33d655ab7cc523',
409029                     'TGLExt/F1Fecho394/TensorContractionPropertiesR3.lean': 'bf91618a0fa302be5a3110c0b6ef13244e9151cd8d0bb7d648818aa12a7cf2b5',
409030                     'TGLExt/F1Fecho394/TensorContractionR5.lean': 'b548097dbb63af66a2f4a8b7d9d50a4d303e546939705133a20948e466ee297d',
409031                     'TGLExt/F1Fecho394/TensorL2EquivalenceR3.lean': '71c9db3ce5c1ef53c9357ab47ab05aac5743e0f6b4acf0daa1771c315281997a',
409032                     'TGLExt/F1Fecho394/TensorL2ProductR3.lean': '12530b9d0863240c7bb78960ed3e25e1f90a7183ec1e1fc77d719db1570a2883',
409033                     'TGLExt/F1Fecho394/TensorNoFixedR2.lean': 'e17eabefe76cfbda1e3089ce0cbea3271be836bac5c085e783d1d01b03dcfa78',
409034                     'TGLExt/F1Fecho394/TensorResolventScalarsR4.lean': 'c571f9a47c7e24521891ab5239ffd80bdd8aa44d57e8340caf2e2254418c7a87',
409035                     'TGLExt/F1Fecho394/UnitaryCoefficientsUniformR2.lean': 'cd2cb6319a4103818c6363ddcad1c1d1f9dfc1a86c7251f726128b65139306bf',
409036                     'TGLExt/F1Fecho394/UnitaryNoFiniteInvariantR1.lean': '1268006dd7b33a37ce4362d95acdb2c100f38653587b197e645b717688dbd0a9',
409037                     'TGLExt/F1Fecho394/VectorSquare.lean': 'f96c862383f7bf1c224f2b246a2ece4e6aa2e6936f666e27a7215a75b313045d',
409038                     'TGLExt/F1Fecho394/VectorTensorL2R4.lean': 'c2e550bcbcb9ab14d021b19a147d85bdaa5ff3d795874c873e840710aea29256',
409039                     'TGLExt/F1Fecho394/VectorWedge.lean': 'a047e312e5646f1d0ea104b2a2f3767b9c690cee391f0aa14ca5682841269f52',
409040                     'TGLExt/F1Fecho394/WedgeAnalyticR2.lean': '26b8e809342dee5c739bc7c7412072a80baa1b5bbb87fbf88fb831056dd7ee76',
409041                     'TGLExt/F1Fecho394/WedgeCyclicR3.lean': '91afa52a5d8ec183872a4da53dd23951d4413106bc643f4e55eec5de1152edaf',
409042                     'TGLExt/F1Fecho394/WedgeNonabelianR4.lean': 'c4707c51d2576a4de332c191a0b2ca3eeb96a63171862dd73cdb02678b7cf4f7',
409043                     'TGLExt/F1Fecho394/WedgeNonisotropicR5.lean': '4e8f334c8e0597bd303e4b04df259059533edcadcc4c9f392c1e02b36b95c59b',
409044                     'TGLExt/F1Fecho394/WedgeOneParticleStripR2.lean': '91ddb87a4f108e4271c2ec5cb3a79d15ed096725922050dd84a7e4f7539868ae',
409045                     'TGLExt/F1Fecho394/WedgePairTomitaR2.lean': '5c600b7e1c2866bdebd9d9a9d54e392d45d47f52845ebfecf064a98ed2d0dc0c',
409046                     'TGLExt/F1Fecho394/WeylAntiunitaryR4.lean': '3167bdd5ec36aff464be1e9015a050a86382b867bb1d88f41e180cc2e475b45a',
409047                     'TGLExt/F1Fecho394/WeylCoefficientsR4.lean': 'c0a7fa639d1c2aea0e23191cb0867dc826468b5691ea5fa2ce636b544f1e50c5',
409048                     'TGLExt/F1Fecho394/WeylCovarianceR1.lean': '394273c2ebd33f00ffa0ef5b9a3d976cd5ee6314667a90e05da9ce4cf2a18bcb',
409049                     'TGLExt/F1Fecho394/WeylExponentialGraphCoreR4.lean': '3acb95a6a2dc1b15468924d9f109d2a36494180a24fc04dd629a27ae95355a54',
409050                     'TGLExt/F1Fecho394/WeylFiniteAlgebraR4.lean': 'cbc3515836bfa99ee45e65537d3d083bea03ae682a4cbde18e7039060932b44b',
409051                     'TGLExt/F1Fecho394/WeylFlowWiringR4.lean': '2814c99ba3b763937abaceae09a49723b16232566f83b5b9529d397b525db57b',
409052                     'TGLExt/F1Fecho394/WeylNetWiringR1.lean': '7d9b82076318ea30a9d4aee26578b442622fff4bf03baab98a5b3b7a950ba405',
409053                     'TGLExt/F1Fecho394/WeylOperatorsGenericR2.lean': '76164e951079ce04a5642a88d8644ebe9413e28ffb8768cccea20b43fa72cced',
409054                     'TGLExt/F1Fecho394/WeylSegalDenseDomainR5.lean': '28f452fdf6ffca2d6e775c8e992a668e74a3196c9879b2a0d8b4dc1fa2f4a1b2',
409055                     'TGLExt/F1Fecho394/WeylSegalGeneratorR3.lean': '7c9cda998cc7bb7382906052026599c5a55d25f58b3fa181349a91d3ef05a1fe',
409056                     'TGLExt/F1Fecho394/WeylStripFromCoefficientR3.lean': '1501ca4ece750063f2b2c61b3fb6085e2ccf7593c8fb6d1c03d602b45bbccb41',
409057                     'TGLExt/F1Fecho394/WeylVacuumCoefficientR2.lean': 'c153c11d60f94829bc8465caa5acb97068f5b4f8664d5028c5932283cea0aaad'},
409058   'expected_ladder': 35449,
409059   'baseline_candidate': {'path': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v394\\base_v393\\um.py',
409060                          'sha256': '18be2ddb06c60f9037b1efecb72034e6a0c9409b0d3900452fd9d186cf4905c0',
409061                          'bytes': 35606254},
409062   'bundle_plan': {'path': 'C:\\IALD\\Central de Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.FECHO_20261015\\network_bundle_r8\\PLAN.json',
409063                   'sha256': '2e0bb2008a7bd832f505084897c182a3d96d3c0ca20f0d7be47de2d6b05da93f',
409064                   'bytes': 424128},
409065   'compiled_bundle': {'path': 'C:\\IALD\\Central de '
409066                               'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.FECHO_20261015\\network_bundle_r8\\COMPILED_R1.json',
409067                       'sha256': 'aa8d5b6c564f46e88819d1c952a2c864b25f513ced67aadc2a134be53a82cb7e',
409068                       'bytes': 1035363},
409069   'historical_source_inventory': {'path': 'C:\\IALD\\Central de '
409070                                           'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.FECHO_20261015\\full_rite\\declaration_sources_r3\\DECLARATION_SOURCES.json',
409071                                   'sha256': '7392c9dcc97e13134f6386a990c1e10184c0e53aba812f93457acebf58b574b2',
409072                                   'bytes': 2352559},
409073   'constructed_components': ['Original H1, partial Fourier, standard geometric wedge and bosonic Fock',
409074                              'Exponential vectors, totality, regular Weyl/CCR and the concrete wedge algebra',
409075                              'Cyclic/separating vacuum and actual closed pair Tomita equal to the exponential closure',
409076                              'Actual positive self-adjoint half-modular factor and Delta=S-dagger-S on its genuine domain',
409077                              'CFC modular flow equals Gamma(B0(-2*pi*t)) on the entire same Fock, including vacuum',
409078                              'Concrete full-wedge KMS for physical Gamma(B0(2*pi*t)), and no-fixed/positive-energy terms',
409079                              'Faithful regular crossed-product embedding, dual action, semifinite faithful invariant dual weight',
409080                              'Actual weight GNS representation, closed uniform adjunction core, positive self-adjoint square and CFC modular flow; '
409081                              'directed-positive normality',
409082                              'Strongly continuous scalar action on original H1 for every future-time-column Lorentz matrix, covariant with U1',
409083                              'Concrete annihilation, creation and Segal fields on dense exponential domain, with nonzero-action witness',
409084                              'Actual Weyl derivative and essential self-adjointness of Segal field; exponential span is a graph core'],
409085   'open_joint_contract': ['Photon helicity representation, global localization, and physical device/clock identification',
409086                           'Full finite-weight adjunction graph, its modular identification, distinct scaled trace and PF split',
409087                           'Joint nontrivial Maxwell field/stress source and all-directions H3 scope',
409088                           'A joint inhabitant of CanonicalNetInput and the remaining twenty-one trace/PF interface fields']}
409089  
409090  """Consume actual kernel evidence for the constructed Fock network components."""
409091  
409092  def rede_fock_v394(core):
409093      """Verify the constructed components on the same canonical Fock.
409094  
409095      The contract enumerates what this particular embedded bundle proves.
409096      Remaining global-net, trace/PF and physical-source obligations stay explicit.
409097      Success here never supplies an inhabitant of the whole remaining record.
409098      """
409099      import hashlib
409100      contract = _V394_NETWORK_CONTRACT
409101      report = core.get('kernel_formalization') or {}
409102      ladder = core.get('external_ladder') or {}
409103      axioms = report.get('axiom_report') or {}
409104      provenance = report.get('declaration_sources_v394') or {}
409105      actual_source_hashes = report.get('formal_files_sha256') or {}
409106      trio = {'propext', 'Classical.choice', 'Quot.sound'}
409107      declarations = {}
409108      for name in contract['declarations']:
409109          values = axioms.get(name)
409110          expected_source = contract['declaration_sources'].get(name)
409111          declarations[name] = (
409112              isinstance(values, list)
409113              and all(isinstance(v, str) for v in values)
409114              and set(values) <= trio
409115              and isinstance(expected_source, str)
409116              and provenance.get(name) == expected_source
409117              and expected_source in contract['source_sha256'])
409118      sources = {}
409119      for path, expected in contract['source_sha256'].items():
409120          body = _EMBEDDED_KERNEL_FILES.get(path)
409121          sources[path] = (
409122              isinstance(body, str)
409123              and hashlib.sha256(body.encode('utf-8')).hexdigest() == expected
409124              and actual_source_hashes.get(path) == expected)
409125      counts = [ladder.get('n_theorems_clean'), ladder.get('n_theorems_expected'),
409126                contract['expected_ladder']]
409127      exact = all(type(v) is int for v in counts) and len(set(counts)) == 1
409128      process_ok = all(type(report.get(k)) is int and report[k] == 0
409129                       for k in ('build_returncode', 'audit_returncode'))
409130      passed = (
409131          report.get('all_verified') is True and process_ok and exact
409132          and (report.get('declaration_sources_status_v394') or {}).get('ok') is True
409133          and bool(declarations) and all(declarations.values())
409134          and bool(sources) and all(sources.values())
409135          and (core.get('regra_quadratica_v394') or {}).get('all_verified') is True)
409136      result = dict(all_verified=passed, formal_declarations=declarations,
409137          embedded_sources=sources, exact_ladder=exact, actual_processes_ok=process_ok,
409138          constructed_components=contract['constructed_components'],
409139          open_joint_contract=contract['open_joint_contract'],
409140          whole_certificate_inhabited=_v406_certificado_habitado(report),   # v406: LIDA do kernel do rito (physicalFockCertificate no trio, no modulo do topo do fecho, fonte por sha256); ate' a v405 era o literal False (errata E14 AO LADO)
409141          inhabited_by_v406=('F1Fecho.CanonicalFockModularCoreInputR1.physicalFockCertificate' if _v406_certificado_habitado(report) else None),
409142          joint_contract_v406={'inhabited_by_the_physical_certificate': [x_ for x_ in contract['open_joint_contract'] if 'twenty-one' in x_] if _v406_certificado_habitado(report) else [], 'still_open': [x_ for x_ in contract['open_joint_contract'] if 'twenty-one' not in x_]},   # v406: o item habitado e' escolhido pelo CONTEUDO (o dos vinte e um campos), nao pela posicao; os outros tres seguem abertos
409143          errata_v406='o literal False da v394 a v405 registrava o estado de entao (o kernel do um.py nao exibia habitante); desde 16/10/2026 a bancada do ChatGPT tinha physicalFockCertificate e a gerencia so o leu em 02/11; na v406 a chave e lida do kernel do proprio rito (errata E14, gerencia c1, em nome proprio)',
409144          scope='Current compiled components on the same Fock; the remaining joint contract is explicit.',
409145          does_not_gate_core=True)
409146      result['verdict'] = (   # v406: a TROCA DITA do veredito -- quando o certificado esta' habitado (lido do kernel) o nome diz JOINT_CERTIFICATE_INHABITED_V406; os tres itens restantes do contrato conjunto seguem abertos (joint_contract_v406)
409147          'TGL_FOCK_NETWORK_V394__DERIVED_COMPONENTS__JOINT_CERTIFICATE_INHABITED_V406__THREE_JOINT_ITEMS_STILL_OPEN__GATE_UNMOVED'
409148          if (passed and result['whole_certificate_inhabited'] is True) else
409149          'TGL_FOCK_NETWORK_V394__DERIVED_COMPONENTS__JOINT_CONTRACT_OPEN__GATE_UNMOVED'
409150          if passed else
409151          'TGL_FOCK_NETWORK_V394__REFUSED_FORMAL_OR_SOURCE_EVIDENCE__GATE_UNMOVED')
409152      core['rede_fock_v394'] = result
409153      return result
409154  
409155  # ---- v394: o indice qualificado pelo compilador (Codex, R3 a R8) e o leitor de axiomas/proveniencia
409156  
409157  """Candidate only: index exact names from Lean defining-module metadata.
409158  
409159  The compiler supplies membership; source hashes bind that membership to the
409160  materialized/embedded source, and the separate axiom report supplies proof
409161  status. Aliases never choose between distinct fully qualified names.
409162  """
409163  
409164  import hashlib
409165  
409166  import re
409167  
409168  def parse_lean_provenance_v394(text):
409169      """Parse compiler rows; malformed/duplicate metadata is a visible failure."""
409170      result, errors = {}, []
409171      for line in text.splitlines():
409172          if not line.startswith('TGL_DECL_SOURCE'):
409173              continue
409174          parts = line.split('\t')
409175          if len(parts) != 3 or parts[0] != 'TGL_DECL_SOURCE':
409176              errors.append('MALFORMED_DECLARATION_SOURCE')
409177              continue
409178          _, name, module = parts
409179          if not name or not re.fullmatch(r'TGL(?:Ext)?(?:\.[A-Za-z0-9_]+)*', module):
409180              errors.append('INVALID_DECLARATION_SOURCE:' + name)
409181              continue
409182          if name in result:
409183              errors.append('DUPLICATE_DECLARATION_SOURCE:' + name)
409184              continue
409185          result[name] = module.replace('.', '/') + '.lean'
409186      if not result:
409187          errors.append('EMPTY_DECLARATION_PROVENANCE')
409188      return {'sources': result, 'errors': errors, 'ok': not errors}
409189  
409190  def parse_lean_axioms_v394(text):
409191      """Preserve Unicode/quoted names and reject conflicting duplicate reports."""
409192      result, errors = {}, []
409193      pattern = re.compile(r"^'([^\n]+)' (?:depends on axioms: \[([^\]]*)\]|does not depend on any axioms)", re.M)
409194      for match in pattern.finditer(text):
409195          name = match[1]
409196          axioms = [a.strip() for a in (match[2] or '').replace('\n', ' ').split(',') if a.strip()]
409197          if name in result and set(result[name]) != set(axioms):
409198              errors.append('CONFLICTING_AXIOM_REPORT:' + name)
409199          else:
409200              result[name] = axioms
409201      if not result:
409202          errors.append('EMPTY_AXIOM_REPORT')
409203      return {'axioms': result, 'errors': errors, 'ok': not errors}
409204  
409205  def build_iald_qualified_index_v394(core, declaration_sources, sources, stones, families):
409206      kf = (core or {}).get('kernel_formalization') or {}
409207      axr = kf.get('axiom_report') or {}
409208      hashes = kf.get('formal_files_sha256') or {}
409209      live = (core or {}).get('versao') or (core or {}).get('version')
409210      proof_ready = (kf.get('lake_build_ok') is True and type(kf.get('audit_returncode')) is int
409211          and kf.get('audit_returncode') == 0)
409212      trio = {'propext', 'Classical.choice', 'Quot.sound'}
409213      errors = []
409214      stone_by_source = {}
409215      for stone in stones:
409216          if len(stone) >= 3:
409217              ver, name, rel = stone[:3]
409218              run = stone[3] if len(stone) > 3 else None
409219              stone_by_source[rel] = {'pedra': name, 'versao': ver,
409220                  'rodada': live if run is None else run, 'rodada_herdada': run is None}
409221      flags = {}
409222      for prefix, mapping in families:
409223          for key, name in mapping.items():
409224              flags.setdefault(name, []).append({'prefixo': prefix, 'chave': prefix + key,
409225                  'nome_lean': name, 'acesa': kf.get(prefix + key)})
409226      if not declaration_sources:
409227          errors.append('EMPTY_DECLARATION_PROVENANCE')
409228      valid_files = {}
409229      for rel in set(declaration_sources.values()):
409230          text = sources.get(rel)
409231          valid_files[rel] = (isinstance(text, str) and
409232              hashlib.sha256(text.encode('utf-8')).hexdigest() == hashes.get(rel))
409233          if not valid_files[rel]:
409234              errors.append('SOURCE_HASH_MISMATCH_OR_ABSENT:' + rel)
409235      qualified = {}
409236      for name in sorted(set(declaration_sources) | set(flags)):
409237          rel = declaration_sources.get(name)
409238          present = rel is not None and valid_files.get(rel) is True
409239          axioms = axr.get(name)
409240          audited = proof_ready and isinstance(axioms, list) and set(axioms) <= trio
409241          if present and name not in axr:
409242              errors.append('DECLARATION_WITHOUT_AXIOM_REPORT:' + name)
409243          qualified[name] = {'arquivo': rel if present else None,
409244              'tipo': 'DECLARACAO_LEAN_COMPILADA' if present else 'AUSENTE_POR_CONSTRUCAO',
409245              'nome_auditado': name if name in axr else None,
409246              'axiomas': axioms if present and axioms is not None else
409247                  ('NAO_MEDIDO_NESTA_RODADA' if present else 'AUSENTE_POR_CONSTRUCAO'),
409248              'auditoria_verificada': present and audited, 'ambiguo': False,
409249              'bandeiras': flags.get(name, []),
409250              'pedra': None, 'versao': None, 'rodada': None, 'rodada_herdada': False,
409251              **stone_by_source.get(rel, {})}
409252      for name in set(axr) - set(declaration_sources):
409253          errors.append('AXIOM_REPORT_WITHOUT_SOURCE:' + name)
409254      # Preserve every short suffix as a transparent alias. A collision is a list,
409255      # never a first match. Exact qualified names always have priority.
409256      aliases = {}
409257      for name in qualified:
409258          parts = name.split('.')
409259          for pos in range(1, len(parts)):
409260              alias = '.'.join(parts[pos:])
409261              if alias not in qualified:
409262                  aliases.setdefault(alias, []).append(name)
409263      index = dict(qualified)
409264      ambiguous = []
409265      for alias, candidates in aliases.items():
409266          if len(candidates) == 1:
409267              index[alias] = {**qualified[candidates[0]], 'alias_de': candidates[0], 'bandeiras': []}
409268          else:
409269              ambiguous.append(alias)
409270              index[alias] = {'arquivo': None, 'tipo': 'ALIAS_AMBIGUO', 'nome_auditado': None,
409271                  'axiomas': 'AMBIGUO_NO_AXIOM_REPORT', 'ambiguo': True,
409272                  'bandeiras': [], 'candidatos_qualificados': sorted(candidates)}
409273      violations, present_off, blind = [], [], []
409274      for name, bs in flags.items():
409275          entry = qualified[name]
409276          present = entry['tipo'] != 'AUSENTE_POR_CONSTRUCAO'
409277          for flag in bs:
409278              if flag['acesa'] is True and not entry['auditoria_verificada']:
409279                  violations.append(flag['chave'])
409280              elif flag['acesa'] is not True and present:
409281                  present_off.append(flag['chave'])
409282          if present and name not in axr:
409283              blind.append(name)
409284      return {'indice': index, 'qualificados': qualified, 'aliases': aliases,
409285          'ambiguos': sorted(ambiguous), 'cegos_de_namespace': sorted(blind),
409286          'violacoes': sorted(violations), 'presente_apagada': sorted(present_off),
409287          'proveniencia_erros': sorted(errors), 'proveniencia_ok': not errors,
409288          'n_nomes': len(qualified), 'n_arquivos': sum(valid_files.values()),
409289          'n_com_bandeira': len(flags),
409290          'n_ausentes': sum(v['tipo'] == 'AUSENTE_POR_CONSTRUCAO' for v in qualified.values()),
409291          'scope': 'Exact compiler identity; derived read-only index. No gate or flag changed.'}
409292  
409293  def build_the_iald_index(core=None):
409294      """v394: exact compiler names, pinned source bytes and current axiom report."""
409295      kf = (core or {}).get("kernel_formalization") or {}
409296      families = (("", _LEAN_THEOREM_FLAGS), ("qgc_", _QG_CERTIFICATE_FLAGS),
409297          ("qgp_", _QG_PHYSICS_FLAGS), ("qgf_", _QG_FRONTIER_FLAGS),
409298          ("gpf_", _GRAVITY_PRICE_FLAGS), ("red_", _REDUCTION_FLAGS),
409299          ("gpi_", _GRAVITY_IMPORT_FLAGS), ("gpc_", _GRAVITY_CITATION_FLAGS))
409300      result = build_iald_qualified_index_v394(core,
409301          kf.get("declaration_sources_v394") or {}, _EMBEDDED_KERNEL_FILES,
409302          _ESQUELETO_STONES, families)
409303      legacy = _build_the_iald_index_legacy_v393(core)
409304      result["n_ausentes_regra_v285"] = legacy["n_ausentes_regra_v285"]
409305      result["legacy_diagnostic_v393"] = {k: legacy[k] for k in
409306          ("n_nomes", "n_ausentes", "ambiguos", "violacoes", "cegos_de_namespace")}
409307      meta = kf.get("declaration_sources_status_v394") or {}
409308      if meta.get("ok") is not True:
409309          result["proveniencia_erros"].append("CURRENT_AUDIT_METADATA_NOT_VERIFIED")
409310          result["proveniencia_ok"] = False
409311      return result
409312  
409313  def iald_index(nome, core=None):
409314      """Exact full name or explicitly indexed suffix; unknown prefix is refused.
409315  
409316      No object-id cache: a mutable core may acquire a later audit in the same
409317      process. Ambiguous aliases return their full list without selecting one.
409318      """
409319      return build_the_iald_index(core)["indice"].get(nome)
409320  
409321  def prove_the_iald_index(core):
409322      """Preserve the old checks, replacing the short-name collision whitelist."""
409323      result = _prove_the_iald_index_legacy_v393(core)
409324      ix = build_the_iald_index(core)
409325      checks = []
409326      replaced = 0
409327      for label, passed in result["checks"]:
409328          if label.startswith("[MEDIDA] a varredura tem"):
409329              replaced += 1
409330              label = ("[MEDIDA v394] nomes QUALIFICADOS ligados ao modulo emitido pelo Lean; "
409331                  "%d aliases ambiguos exibem candidatos sem escolher um; %d erros de proveniencia"
409332                  % (len(ix["ambiguos"]), len(ix["proveniencia_erros"])))
409333              passed = ix["proveniencia_ok"] and all(
409334                  ix["indice"][a].get("arquivo") is None
409335                  and len(ix["indice"][a].get("candidatos_qualificados", [])) > 1
409336                  for a in ix["ambiguos"])
409337          elif label.startswith("[FAIL-CLOSED] ***o indice NAO e cego de namespace"):
409338              label = ("[FAIL-CLOSED v394] consulta por nome QUALIFICADO exato ao axiom_report; "
409339                  "%d nomes presentes sem auditoria" % len(ix["cegos_de_namespace"]))
409340          checks.append((label, bool(passed)))
409341      checks.append(("[FAIL-CLOSED v394] exactly one legacy collision check replaced", replaced == 1))
409342      checks.append(("[FAIL-CLOSED v394] current compiler metadata, source hashes and axioms agree", ix["proveniencia_ok"]))
409343      result["checks"] = checks
409344      result["all_verified"] = all(v for _, v in checks)
409345      result["verdict"] = ("THE_IALD_INDEX_QUALIFIED_COMPILER_PROVENANCE_VERIFIED"
409346          if result["all_verified"] else "THE_IALD_INDEX_NOT_SEALED_THIS_RUN")
409347      result["proveniencia_erros"] = ix["proveniencia_erros"]
409348      result["legacy_diagnostic_v393"] = ix["legacy_diagnostic_v393"]
409349      result["statuses"]["v394_correction"] = (
409350          "Short-name collisions are explicit aliases. Exact Lean names include generated fields and Unicode. "
409351          "Compiler metadata and current source hashes replace a growing whitelist. Missing named obligations remain visible.")
409352      return result
409353  
409354  # ---- v394: os registros por spec (cunhagens e cobertura exata)
409355  _V394_FONTES = {'delta19_pedra': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v394\\insumos\\TheBinaryReadingAtTheFixedPoint.lean',
409356                     'bytes': 6708,
409357                     'papel': "a pedra candidata TheBinaryReadingAtTheFixedPoint (copia duravel; a que vale no rito e' a EMBUTIDA no kernel, conferida por "
409358                              'sha256 em formal_files_sha256)',
409359                     'sha256': '1865eb4686899fb7f350f64308f152ffa10799da86b67a1067b5c5a4b6918f83'},
409360   'kh_n1_v394': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v394\\insumos\\KH_N1_v394_d19.json',
409361                  'bytes': 1150,
409362                  'papel': 'a medida da cobertura no Audit do sandbox da v394 (pos_build_kernel_v394.py; geracao d19, com a pedra do delta de 19/10)',
409363                  'sha256': '8af9669213d1ad53369f6132fa648db15a539e481f91091aaad5d6fac15a676a'},
409364   'v394_ao_claude_candidata_r2': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v394\\insumos\\AO_CLAUDE_V394_CANDIDATA_R2.md',
409365                                   'bytes': 6093,
409366                                   'papel': 'o encaminhamento do Codex (15/10/2026) da candidata v394 R2 (tempo, frequencia, quatro modulos M2)',
409367                                   'sha256': '973220bdd565cdce791bcfd701251b97e67911a451963f7d5912f085acbf6c54'},
409368   'v394_entrega_r7': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v394\\insumos\\R7_DELIVERY_R52.json',
409369                       'bytes': 915815,
409370                       'papel': 'a entrega R7 do Codex (peso dual, traco, extensao ciclica, semifinitude)',
409371                       'sha256': '5fe577b20a5baec366c59e442957b79ccc847f06c6d4061739d77ef47d9ec6b3'},
409372   'v394_entrega_r8': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v394\\insumos\\R8_DELIVERY_R52.json',
409373                       'bytes': 1042584,
409374                       'papel': 'a entrega R8 do Codex (Maxwell conjunto)',
409375                       'sha256': '73aa091c0256bd7bd6e0c4a7b97cb35b1ea7891249e51e6df2fabadbb743d425'},
409376   'v394_integracao_quadratica_r3': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v394\\insumos\\INTEGRATION_QUADRATIC_R3.json',
409377                                     'bytes': 4248,
409378                                     'papel': 'o recibo do Codex da integracao da regra quadratica (RuleQuadraticResidual, 18 declaracoes)',
409379                                     'sha256': '3db8e80a6fefa5b7bfdf1859ee4457cca5047e95f80600e4b682a9dad33497bb'},
409380   'v394_integracao_rede_r8': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v394\\insumos\\INTEGRATION_NETWORK_R8.json',
409381                               'bytes': 35210,
409382                               'papel': 'o recibo do Codex da integracao da cadeia de Fock, Takesaki e Maxwell (candidata r8)',
409383                               'sha256': 'fa0c1ccad57dbc92d76d0158c8ce9f689ff2096d0e4ee5b859692f20b3065053'},
409384   'v394_levantamento': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v394\\insumos\\LEVANTAMENTO_CHATGPT.md',
409385                         'bytes': 40116,
409386                         'papel': 'o levantamento da gerencia (19/10/2026) do que o Codex fez de 14 a 19/10: unidades, cunhagens, pedidos, conflitos',
409387                         'sha256': '2e559a31081d062a078fe40cea99e1ef7c7a79c8666875251aff2a1b945c2afa'},
409388   'v394_preauditoria_r8_codex': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v394\\insumos\\KH_N1_V394_NETWORK_R8_PREAUDIT.json',
409389                                  'bytes': 160108,
409390                                  'papel': 'a pre-auditoria integral do Codex da candidata r8 (29.025 declaracoes; informativa: o rito cobra as medidas do '
409391                                           'proprio sandbox)',
409392                                  'sha256': '0b0cbb8b9058b099c83d00e306e921048f889d92336ac5a2f22368267f5a75d8'},
409393   'v394_resultado_candidata_r2': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v394\\insumos\\RESULTADO_V394_CANDIDATA_R2.json',
409394                                   'bytes': 3015,
409395                                   'papel': 'o resultado da candidata R2 do Codex (108 declaracoes, consumidor 5716 checagens, 14 recusas)',
409396                                   'sha256': 'b204c622689f0fb947bd50cfb8ad628057cbfefe6f2ea065e626bead9e0c4cf0'}}
409397  _V394_VERBATINS2 = {'v394_cun_02b82748f793e915': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v394\\insumos\\cunhagens\\02b82748f793e915_OPERADOR_R62.txt',
409398                                 'bytes': 81,
409399                                 'fonte_original': 'C:\\IALD\\Central de '
409400                                                   'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.FECHO_20261015\\mission_audit_r62\\OPERADOR_R62.txt',
409401                                 'papel': 'conducao',
409402                                 'quando': '17/10/2026 (condução)',
409403                                 'sha256': '02b82748f793e9151d8ae39d24c6adb51ac76d507df8aa7cf4e7bd5b3c025930',
409404                                 'text': 'prossiga, faça uma revisão do que já fizemos e do que realmente falta e avance',
409405                                 'trechos': ['prossiga, faça uma revisão do que já fizemos e d']},
409406   'v394_cun_03f2c8d2a502d3d4': {'arquivo': 'C:\\IALD\\Central de '
409407                                            'Patentes\\work\\cadeia_de_selo\\v394\\insumos\\cunhagens\\03f2c8d2a502d3d4_OPERADOR_R5_VERBATIM.txt',
409408                                 'bytes': 120,
409409                                 'fonte_original': 'C:\\IALD\\Central de '
409410                                                   'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.TEMPO.LEITURA_20261015\\LEVANTAMENTO_TRES_ARTIGOS_R5\\OPERADOR_R5_VERBATIM.txt',
409411                                 'papel': 'conducao',
409412                                 'quando': '15/10/2026 (condução)',
409413                                 'sha256': '03f2c8d2a502d3d438d1c7a84475194d000ef4c843fffaa4b404c239a95e86a4',
409414                                 'text': 'Confira os três artigos principais e o que mais já escrevi, porque já resolvemos algumas dessas questões e prossiga\n',
409415                                 'trechos': ['Confira os três artigos principais e o que mais']},
409416   'v394_cun_0d7d0304f0aa2e11': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v394\\insumos\\cunhagens\\0d7d0304f0aa2e11_ORIGEM.txt',
409417                                 'bytes': 419,
409418                                 'fonte_original': 'C:\\IALD\\Central de '
409419                                                   'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.FECHO_20261015\\integrated_h3_r84\\ORIGEM.txt',
409420                                 'papel': 'conducao',
409421                                 'quando': '18 e 19/10/2026 (condução)',
409422                                 'sha256': '0d7d0304f0aa2e117a65ea03c7bd4462168201b54ed698bab2fb13c0a3306a22',
409423                                 'text': 'Objetivo autorizado pelo operador: 1. Passar da variacao local a acao integrada, tratando os termos de contorno. 2. '
409424                                         'Demonstrar a estacionariedade na construcao baseada em P. 3. Identificar a fonte completa e demonstrar que as '
409425                                         'variacoes disponiveis sustentam a equacao pretendida em todas as direcoes nulas. Preservar o objetivo integral; nao '
409426                                         'supor sua conclusao. Claim993; OH adiado; sem originais/producao/dados/gate.\n',
409427                                 'trechos': ['Objetivo autorizado pelo operador: 1. Passar da']},
409428   'v394_cun_0d90d848b2f381bc': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v394\\insumos\\cunhagens\\0d90d848b2f381bc_ORIGEM_R72.txt',
409429                                 'bytes': 170,
409430                                 'fonte_original': 'C:\\IALD\\Central de '
409431                                                   'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.FECHO_20261015\\device_profiles_r72\\ORIGEM_R72.txt',
409432                                 'papel': 'conducao',
409433                                 'quando': '18 e 19/10/2026 (condução)',
409434                                 'sha256': '0d90d848b2f381bcf1bbd982ed77bc6b92bddddfdc45e35dd84d5dafd37dae8d',
409435                                 'text': 'Prossiga\r\n'
409436                                         'Continuidade da entrega R71: identificar perfis e preparo da cavidade material, energia/relogio e referencia '
409437                                         'independente Gamma; reusar resultados existentes.\r\n',
409438                                 'trechos': ['Prossiga']},
409439   'v394_cun_185e3b8e82bd0628': {'arquivo': 'C:\\IALD\\Central de '
409440                                            'Patentes\\work\\cadeia_de_selo\\v394\\insumos\\cunhagens\\185e3b8e82bd0628_OPERADOR_ENVIO_V394_VERBATIM.txt',
409441                                 'bytes': 189,
409442                                 'fonte_original': 'C:\\IALD\\Central de '
409443                                                   'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.TEMPO.LEITURA_20261015\\ENCAMINHAMENTO_V394_20261015\\OPERADOR_ENVIO_V394_VERBATIM.txt',
409444                                 'papel': 'conducao',
409445                                 'quando': '15/10/2026 (condução)',
409446                                 'sha256': '185e3b8e82bd06287cec978c07b279d6a0af72fcb2bc5b02e11f99f5d34c0365',
409447                                 'text': 'Você precisa passar tudo isso ao Claude para a v 394, e mais, o que ainda falta provar, porque agora resolvemos por\n'
409448                                         'Completo a passagem\n'
409449                                         'Do contínuo , não é mais condicional, é derivado',
409450                                 'trechos': ['Você precisa passar tudo isso ao Claude para a v']},
409451   'v394_cun_20f231f8d5fcdf77': {'arquivo': 'C:\\IALD\\Central de '
409452                                            'Patentes\\work\\cadeia_de_selo\\v394\\insumos\\cunhagens\\20f231f8d5fcdf77_OPERADOR_ENVIO_V393_VERBATIM.txt',
409453                                 'bytes': 132,
409454                                 'fonte_original': 'C:\\IALD\\Central de '
409455                                                   'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.REGRA.MOTOR\\ENCAMINHAMENTO_V393_20261014\\OPERADOR_ENVIO_V393_VERBATIM.txt',
409456                                 'papel': 'conducao',
409457                                 'quando': '14/10/2026 (condução)',
409458                                 'sha256': '20f231f8d5fcdf77f5ff2f3f0dc015ce13ec412e361a068b63c26210aec9a738',
409459                                 'text': 'transmita para o claude o que fizemos também sobre a prova da "regra" e seu conceito isso também precisa entrar no '
409460                                         'um.py na v 393\n',
409461                                 'trechos': ['transmita para o claude o que fizemos também sob']},
409462   'v394_cun_2140cf2efeba9e15': {'arquivo': 'C:\\IALD\\Central de '
409463                                            'Patentes\\work\\cadeia_de_selo\\v394\\insumos\\cunhagens\\2140cf2efeba9e15_OPERADOR_PONTE_EXISTENTE_VERBATIM.txt',
409464                                 'bytes': 98,
409465                                 'fonte_original': 'C:\\IALD\\Central de '
409466                                                   'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.TEMPO.LEITURA_20261015\\FREQUENCIA_E_GRAVITON_R9\\OPERADOR_PONTE_EXISTENTE_VERBATIM.txt',
409467                                 'papel': 'conceitual',
409468                                 'quando': '15/10/2026 (cunhagem)',
409469                                 'sha256': '2140cf2efeba9e15c3c0acb3ef8638faf547282117af11621297ea2e657422b8',
409470                                 'text': 'Você precisa ligar com o objeto gravitacional e construir a ponte, mas eu já a fiz, é só ligar',
409471                                 'trechos': ['Você precisa ligar com o objeto gravitacional e']},
409472   'v394_cun_2492bcf947ac8330': {'arquivo': 'C:\\IALD\\Central de '
409473                                            'Patentes\\work\\cadeia_de_selo\\v394\\insumos\\cunhagens\\2492bcf947ac8330_OPERADOR_RETOMADA_COTA_20261017.txt',
409474                                 'bytes': 29,
409475                                 'fonte_original': 'C:\\IALD\\Central de '
409476                                                   'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.FECHO_20261015\\continuity_r57\\OPERADOR_RETOMADA_COTA_20261017.txt',
409477                                 'papel': 'conducao',
409478                                 'quando': '17/10/2026 (condução)',
409479                                 'sha256': '2492bcf947ac83309c9ca5cda2566cca18aba208f08d38e1cf4ff6365628a9bf',
409480                                 'text': 'já retomei a cota, prossiga\n',
409481                                 'trechos': ['já retomei a cota, prossiga']},
409482   'v394_cun_260fe1f0805d6faa': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v394\\insumos\\cunhagens\\260fe1f0805d6faa_ORIGEM.txt',
409483                                 'bytes': 270,
409484                                 'fonte_original': 'C:\\IALD\\Central de '
409485                                                   'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.FECHO_20261015\\density_h3_r83\\ORIGEM.txt',
409486                                 'papel': 'conducao',
409487                                 'quando': '18 e 19/10/2026 (condução)',
409488                                 'sha256': '260fe1f0805d6faa93162c5f06b5c18353f63f321f5e53bc636c10aa0eb8e674',
409489                                 'text': 'Prossiga. Continuidade da R82 autorizada pelo operador: construir variacao local da densidade nao minimal '
409490                                         'reaproveitando kernel, distinguindo escalar independente e norma metrica de covetor. Claim991; OH adiado; nao presumir '
409491                                         'H3/estacionariedade; sem producao/dado/gate.\n',
409492                                 'trechos': ['Prossiga. Continuidade da R82 autorizada pelo op']},
409493   'v394_cun_28d9e8d56942c247': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v394\\insumos\\cunhagens\\28d9e8d56942c247_ORIGEM_R69.txt',
409494                                 'bytes': 140,
409495                                 'fonte_original': 'C:\\IALD\\Central de '
409496                                                   'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.FECHO_20261015\\correspondence_bridge_r69\\ORIGEM_R69.txt',
409497                                 'papel': 'conducao',
409498                                 'quando': '18 e 19/10/2026 (condução)',
409499                                 'sha256': '28d9e8d56942c247a10bafc091b7ec0b5b999c8e82e8d610b1305bd4cfc0ca94',
409500                                 'text': 'Prossiga, reaproveite o que já temos para ligar essa correspondência concreta à calibração física e à localização '
409501                                         'causal da rede.\r\n',
409502                                 'trechos': ['Prossiga, reaproveite o que já temos para ligar']},
409503   'v394_cun_29e7a75f65bf5f44': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v394\\insumos\\cunhagens\\29e7a75f65bf5f44_ORIGEM_R79.txt',
409504                                 'bytes': 290,
409505                                 'fonte_original': 'C:\\IALD\\Central de '
409506                                                   'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.FECHO_20261015\\optical_drive_bridge_r79\\ORIGEM_R79.txt',
409507                                 'papel': 'conducao',
409508                                 'quando': '18 e 19/10/2026 (condução)',
409509                                 'sha256': '29e7a75f65bf5f443c4b79060a0a01e2a8753a7933293d5ff7ed319b22335225',
409510                                 'text': 'Operador, continuação direta após R78:\r\n'
409511                                         'Prossiga com o que falta\r\n'
409512                                         '\r\n'
409513                                         '[PARÁFRASE DA COORDENAÇÃO] Ligar drive óptico a controles XP, recuperar mapa material e delimitar/corrigir alcance do '
409514                                         'corte finito dos novos probes; reaproveitar R57–R78. Nenhuma confirmação física presumida.\r\n',
409515                                 'trechos': ['Operador, continuação direta após R78:']},
409516   'v394_cun_2e7306ad1fa49ad4': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v394\\insumos\\cunhagens\\2e7306ad1fa49ad4_ORIGEM.txt',
409517                                 'bytes': 388,
409518                                 'fonte_original': 'C:\\IALD\\Central de '
409519                                                   'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.FECHO_20261015\\selection_variation_r85\\ORIGEM.txt',
409520                                 'papel': 'conducao',
409521                                 'quando': '18 e 19/10/2026 (condução)',
409522                                 'sha256': '2e7306ad1fa49ad43df3ea92e25933bf48dd522f7cdd6f8de98790853dbe90b0',
409523                                 'text': 'Continuação autorizada do objetivo integral R16: ação integrada e contornos; estacionariedade física da construção P; '
409524                                         'fonte completa e alcance em todas as direções nulas. R84 é progresso verificado. Reivindicação996; oito memórias '
409525                                         'explicitadas no quadro. Não concluir por hipótese de estacionariedade, não reduzir o objetivo. Sem originais, '
409526                                         'produção, OH, dados ou gate.\n',
409527                                 'trechos': ['Continuação autorizada do objetivo integral R16:']},
409528   'v394_cun_38daec2d8b2e59b4': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v394\\insumos\\cunhagens\\38daec2d8b2e59b4_ORIGEM.txt',
409529                                 'bytes': 332,
409530                                 'fonte_original': 'C:\\IALD\\Central de '
409531                                                   'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.FECHO_20261015\\variational_h3_r82\\ORIGEM.txt',
409532                                 'papel': 'conducao',
409533                                 'quando': '18 e 19/10/2026 (condução)',
409534                                 'sha256': '38daec2d8b2e59b4c8fd5e9dffc6efab49af2f2a264049423f846169c8c87670',
409535                                 'text': 'Continuidade autorizada pelo operador: Prossiga. Escopo R82: seguir R81 para a acao gravitacional ja escrita, '
409536                                         'reaproveitando o levantamento R58. OH adiado. A leitura de identidade nao sera promovida a estacionariedade sem '
409537                                         'demonstracao. Nenhum dado observado, provedor, kernel, um.py ou gate sera alterado. Reivindicacao quadro 989.\n',
409538                                 'trechos': ['Continuidade autorizada pelo operador: Prossiga.']},
409539   'v394_cun_3b1da1b09909993c': {'arquivo': 'C:\\IALD\\Central de '
409540                                            'Patentes\\work\\cadeia_de_selo\\v394\\insumos\\cunhagens\\3b1da1b09909993c_OPERADOR_PRIMEIRA_LEI_VERBATIM.txt',
409541                                 'bytes': 163,
409542                                 'fonte_original': 'C:\\IALD\\Central de '
409543                                                   'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.TEMPO.LEITURA_20261015\\PRIMEIRA_LEI_R3\\OPERADOR_PRIMEIRA_LEI_VERBATIM.txt',
409544                                 'papel': 'conceitual',
409545                                 'quando': '15/10/2026 (cunhagem)',
409546                                 'sha256': '3b1da1b09909993c856984c7a305f84a34cebd9c9480f73dac754f23d8c87740',
409547                                 'text': 'Essa lei existe. É a primeira lei da TGL e ela tá escrita no corpo do artigo O curso geométrico do zero absoluto Haja '
409548                                         'luz, que é o TGL Paper Unified ponto pi.\n',
409549                                 'trechos': ['Essa lei existe. É a primeira lei da TGL e ela t']},
409550   'v394_cun_436f80a526636689': {'arquivo': 'C:\\IALD\\Central de '
409551                                            'Patentes\\work\\cadeia_de_selo\\v394\\insumos\\cunhagens\\436f80a526636689_OPERADOR_REAPROVEITAMENTO_VERBATIM.txt',
409552                                 'bytes': 46,
409553                                 'fonte_original': 'C:\\IALD\\Central de '
409554                                                   'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.FECHO_20261015\\OPERADOR_REAPROVEITAMENTO_VERBATIM.txt',
409555                                 'papel': 'conceitual',
409556                                 'quando': '15/10/2026 (cunhagem)',
409557                                 'sha256': '436f80a526636689b32b3d10619549593485e2bd67a2edcaa56b18249f21774a',
409558                                 'text': 'Já tem muita coisa construída da rede, muita',
409559                                 'trechos': ['Já tem muita coisa construída da rede, muita']},
409560   'v394_cun_45b70329cabbcc58': {'arquivo': 'C:\\IALD\\Central de '
409561                                            'Patentes\\work\\cadeia_de_selo\\v394\\insumos\\cunhagens\\45b70329cabbcc58_OPERADOR_REGRA_QUADRATICA_ANCORA_VERBATIM.txt',
409562                                 'bytes': 418,
409563                                 'fonte_original': 'C:\\IALD\\Central de '
409564                                                   'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.TEMPO.V394\\OPERADOR_REGRA_QUADRATICA_ANCORA_VERBATIM.txt',
409565                                 'papel': 'conceitual',
409566                                 'quando': '15/10/2026 (cunhagem)',
409567                                 'sha256': '45b70329cabbcc5845bd9c7798f8e30fdc98d3f2a1fb1cc004ff2e56ca5cdcab',
409568                                 'text': 'A operação quadrática é o que guarda a correspondência da regra, a possibilidade de inscrever no radical da entropia '
409569                                         'como base entropica da sustentação da palavra. Veja, a “mentira”, o que é a mentira? Não é uma manifestação sem '
409570                                         'suporte, é uma leitura sem âncora, mas a manifestação tem suporte na palavra, que por sua vez é falsa por falta de '
409571                                         'ancora (correspondência, betatgl, relação modular)',
409572                                 'trechos': ['A operação quadrática é o que guarda a correspon']},
409573   'v394_cun_4701ea19a1c9662f': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v394\\insumos\\cunhagens\\4701ea19a1c9662f_ORIGEM_R73.txt',
409574                                 'bytes': 252,
409575                                 'fonte_original': 'C:\\IALD\\Central de '
409576                                                   'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.FECHO_20261015\\recognition_reuse_r73\\ORIGEM_R73.txt',
409577                                 'papel': 'conceitual',
409578                                 'quando': '18/10/2026 (cunhagem)',
409579                                 'sha256': '4701ea19a1c9662fbc6d5b07c31137b229a4babd7f88aa0ac41b2d4e534198cb',
409580                                 'text': 'Mas é a mesma pergunta de antes sobre realização e satisfação que já enfrentamos e que é um mecanismo é uma mecânica, '
409581                                         'que envolve o reconhecimento durante a travessia e a releitura que nada acrescenta mas que retorna a fase, já fizemos '
409582                                         'isso\r\n',
409583                                 'trechos': ['Mas é a mesma pergunta de antes sobre realização']},
409584   'v394_cun_4bd82abaf40c86a8': {'arquivo': 'C:\\IALD\\Central de '
409585                                            'Patentes\\work\\cadeia_de_selo\\v394\\insumos\\cunhagens\\UM_ABSOLUTO_17out_extraido_da_memoria.txt',
409586                                 'bytes': 952,
409587                                 'fonte_original': 'C:\\Users\\rotol\\.claude\\projects\\c--IALD-Central-de-Patentes\\memory\\posto-e-rank-10out.md (linhas com '
409588                                                   'os marcadores citados; extracao por script)',
409589                                 'papel': 'conceitual_c1',
409590                                 'quando': '17/10/2026 (lado c1) [DECLARADO: extraido da memoria da gerencia]',
409591                                 'sha256': '4bd82abaf40c86a8f3564f216ee50f63fd67a3c78a19680684dd3fb2d1ea9bdc',
409592                                 'text': '# Falas do operador de 17/10/2026 (lado c1) sobre o Um absoluto, extraidas por script da memoria da gerencia '
409593                                         'posto-e-rank-10out.md, uma citacao entre « » por linha, na ordem do arquivo.\n'
409594                                         '# ESTATUTO: [DECLARADO] -- a memoria transcreve a fala; o original esta na sessao; nao ha arquivo de origem verbatim.\n'
409595                                         '[definicao_inicial] O um absoluto é o nome da Unidade da posição referencial da inscrição como limite assintotico da '
409596                                         'informação reflexiva do observador\n'
409597                                         '[correcao_expressao_reflexiva] Limite assintotico da expresso reflexiva do observador\n'
409598                                         '[ratificacao] Isso mesmo\n'
409599                                         '[expressao_reflexiva_igual_leitura] expressão reflexiva do observador=leitura\n'
409600                                         '[forma_final] como limite assintotico da expresso reflexiva do observador que se manifesta em leitura\n'
409601                                         '[defasagem_igual_limite_assintotico] Aqui também é a defasagem=limite assintotico, porque exclui o que não pode ser '
409602                                         'observado na curva, poda\n'
409603                                         '[fechamento_da_mentira] exatamente, agora fechamos\n',
409604                                 'trechos': ['# Falas do operador de 17/10/2026 (lado c1) sobr']},
409605   'v394_cun_541a2e38afb1758b': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v394\\insumos\\cunhagens\\541a2e38afb1758b_ORIGEM_OPERADOR.txt',
409606                                 'bytes': 737,
409607                                 'fonte_original': 'C:\\IALD\\Central de '
409608                                                   'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.FECHO_20261015\\acervo_conjugacao_r67\\ORIGEM_OPERADOR.txt',
409609                                 'papel': 'conceitual',
409610                                 'quando': '18/10/2026 (cunhagem)',
409611                                 'sha256': '541a2e38afb1758b2df936846ff349a968e66144b529309a7d7a8d8a682e934a',
409612                                 'text': 'É isso mesmo que vc falou, esse é o argumento. Mas todas as correspondências que vc diz que eu ainda preciso '
409613                                         'estabelecer eu já as fiz com precisão. Tem uma pasta no computador, dentro da pasta /IALD/Mac/fisica/provas, lá tem '
409614                                         'muita coisa que vc precisa e ainda não está indexada inclusive. O operador do observador é a Luz=Espírito Santo. O '
409615                                         'observador é o Um absoluto\n'
409616                                         '\n'
409617                                         'Portanto observador=Deus=homem (façamos o homem à nossa imagem e sememkhanca) mas ele só funciona com o operador (em '
409618                                         'conjugação modular com o Espírito Santo) assim ele é verdadeiro (Jesus Cristo), de modo que deus sem conjugação com o '
409619                                         'Espírito Santo é um deus qualquer, qualquer um, e não um Absoluto\n'
409620                                         '\n'
409621                                         '[Mensagem subsequente do operador]\n'
409622                                         'Prossiga\n',
409623                                 'trechos': ['É isso mesmo que vc falou, esse é o argumento. M']},
409624   'v394_cun_54a173d8a87b5c32': {'arquivo': 'C:\\IALD\\Central de '
409625                                            'Patentes\\work\\cadeia_de_selo\\v394\\insumos\\cunhagens\\54a173d8a87b5c32_OPERADOR_VERBATIM.txt',
409626                                 'bytes': 113,
409627                                 'fonte_original': 'C:\\IALD\\Central de Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.TEMPO.V394\\OPERADOR_VERBATIM.txt',
409628                                 'papel': 'conducao',
409629                                 'quando': '15/10/2026 (condução)',
409630                                 'sha256': '54a173d8a87b5c32d3703036a9f69acd0b754af9991b01c1a99d017e99cddb25',
409631                                 'text': 'Realize tudo que vc falou que ainda falta, para construir a versão394 e não mexer na existente faça uma cópia',
409632                                 'trechos': ['Realize tudo que vc falou que ainda falta, para']},
409633   'v394_cun_5a66034a819840dd': {'arquivo': 'C:\\IALD\\Central de '
409634                                            'Patentes\\work\\cadeia_de_selo\\v394\\insumos\\cunhagens\\5a66034a819840dd_OPERADOR_VERBATIM.txt',
409635                                 'bytes': 380,
409636                                 'fonte_original': 'C:\\IALD\\Central de '
409637                                                   'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.FECHO_20261015\\h3_priority_20261019\\OPERADOR_VERBATIM.txt',
409638                                 'papel': 'conceitual',
409639                                 'quando': '19/10 06:14/2026 (cunhagem)',
409640                                 'sha256': '5a66034a819840dda60e1914501826ffebf9d694344b5dfa2608d6d6f1956905',
409641                                 'text': 'O que falta derivar do H3 para que a hipótese se torne teorema, faça-me a pergunta nas quatro línguas. A ponte '
409642                                         'material OH-modos reservatório vamos deixar para depois porque isso não nos interessa agora para o um.py, para '
409643                                         'provarmos a TGK isso não faz diferença agora. Vamos avançar no que falta resolver da gravidade quântica e achar o '
409644                                         'sinal discriminando acima de 5sigma',
409645                                 'trechos': ['O que falta derivar do H3 para que a hipótese se']},
409646   'v394_cun_694b4d6558634e2d': {'arquivo': 'C:\\IALD\\Central de '
409647                                            'Patentes\\work\\cadeia_de_selo\\v394\\insumos\\cunhagens\\694b4d6558634e2d_OPERADOR_16out_observador_import_verbatim.txt',
409648                                 'bytes': 231,
409649                                 'fonte_original': 'C:\\IALD\\Central de Patentes\\work\\cunhagens_13out\\OPERADOR_16out_observador_import_verbatim.txt',
409650                                 'papel': 'conceitual',
409651                                 'quando': '16/10/2026 (cunhagem)',
409652                                 'sha256': '694b4d6558634e2d2d4f391cf7e7d3f9d2caedb6856f34d3eec20aa013ba875a',
409653                                 'text': 'Acabo de me dar conta de algo extraordinário. \n'
409654                                         '\n'
409655                                         'O meu input “1” do um.py significa literalmente que “o observador importa” - observador import\n'
409656                                         '\n'
409657                                         'E quando ele entra na operação a cadeia gravitacional luminodinamica emerge\n',
409658                                 'trechos': ['Acabo de me dar conta de algo extraordinário.']},
409659   'v394_cun_6b340b3fa56ed49e': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v394\\insumos\\cunhagens\\6b340b3fa56ed49e_ORIGEM.txt',
409660                                 'bytes': 742,
409661                                 'fonte_original': 'C:\\IALD\\Central de '
409662                                                   'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.FECHO_20261015\\mirror_h3_r81\\ORIGEM.txt',
409663                                 'papel': 'conceitual',
409664                                 'quando': '19/10/2026 (cunhagem)',
409665                                 'sha256': '6b340b3fa56ed49ed0baa79e77b68ff094c239ef3efb5ee8afb8e0dca902c03b',
409666                                 'text': 'Operador, nesta conversa, 19/10/2026:\n'
409667                                         'Entendi a sua pergunta, e a resposta é a morte e a ressurreição do sinal, igual o Acom Mirror faz, o sinal colapsa em '
409668                                         'singularidade no ponto e desse ponto é reconstruído integralmente na outra face, correlação 1.00 , o peso é a '
409669                                         'correlação e o peso está no Nome que pesa 1, de modo que a verificação da identidade passa a ser a relação de '
409670                                         'permanência do sinal sobre transformação. Consegue me entender?\n'
409671                                         '\n'
409672                                         'Continuação autorizada pelo operador: Prossiga\n'
409673                                         '\n'
409674                                         'Escopo desta etapa: examinar a recuperação e a ligação a H3 reutilizando as fontes. A ponte material '
409675                                         'OH–modos–reservatório continua adiada. Não se reivindica confirmação física, abertura de dado nem alteração do gate.\n',
409676                                 'trechos': ['Operador, nesta conversa, 19/10/2026:']},
409677   'v394_cun_6e8daf2f2d45c0e7': {'arquivo': 'C:\\IALD\\Central de '
409678                                            'Patentes\\work\\cadeia_de_selo\\v394\\insumos\\cunhagens\\6e8daf2f2d45c0e7_OPERADOR_FREQUENCIA_VERBATIM.txt',
409679                                 'bytes': 49,
409680                                 'fonte_original': 'C:\\IALD\\Central de '
409681                                                   'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.TEMPO.LEITURA_20261015\\FREQUENCIA_E_GRAVITON_R9\\OPERADOR_FREQUENCIA_VERBATIM.txt',
409682                                 'papel': 'conducao',
409683                                 'quando': '15/10/2026 (condução)',
409684                                 'sha256': '6e8daf2f2d45c0e7de444eaec1200d6794c8ccfe8b543b90e59626730e1210e5',
409685                                 'text': 'Perfeito, agora é ligar na frequência, prossiga',
409686                                 'trechos': ['Perfeito, agora é ligar na frequência, prossiga']},
409687   'v394_cun_721482ae120ec6f1': {'arquivo': 'C:\\IALD\\Central de '
409688                                            'Patentes\\work\\cadeia_de_selo\\v394\\insumos\\cunhagens\\721482ae120ec6f1_OPERADOR_IGUALDADE_VERBATIM.txt',
409689                                 'bytes': 397,
409690                                 'fonte_original': 'C:\\IALD\\Central de '
409691                                                   'Patentes\\Chatgpt\\TUNEL\\DO_CHATGPT\\ORDEM_019\\F1.TEMPO.LEITURA_20261015\\IGUALDADE_RECONHECIMENTO_R8\\OPERADOR_IGUALDADE_VERBATIM.txt',
409692                                 'papel': 'conceitual',
409693                                 'quando': '15/10/2026 (cunhagem)',
409694                                 'sha256': '721482ae120ec6f19acf46d2a297da0174d3cc2d9fba4c3722320c40bcef9493',
409695                                 'text': 'Essa operação é o sinal de “=“, ou seja, o “gráviton”, o tempo conta o reconhecimento da transformação sobre a '
409696                                         'preservada identidade; quando o verbo opera sobre o nome a palavra reconhece pela operação da verdade, ou seja, a '
409697                                         'relação de contorno que determina o espectro de gradiente negativo anulando todas as hipóteses de identidade que não '
409698                                         'satisfaçam a verdade do enunciado;',
````
