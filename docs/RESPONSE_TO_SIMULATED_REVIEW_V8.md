# V8 — três pareceres críticos simulados e respostas

Este documento não representa avaliação oficial de KAIS, não usa dados de um parecer real da revista e não assegura aceite. A V8 é um manuscrito para aprovação dos autores, não uma submissão.

## Revisor 1 — originalidade, teoria e relevância

**Parecer:** a pesquisa tem uma questão metodológica concreta, mas a decomposição E=B+L é mera identidade. Trabalhos recentes já demonstram a importância de baselines sem grafo e empregam controles de grau/contagem de arestas. A reivindicação de originalidade deve se restringir ao mecanismo condicional, ao contraexemplo e à avaliação pareada de discrepância, magnitudes e valor de seleção. A teoria para o protótipo gaussiano não explica automaticamente GNNs treinadas.

**Resposta:** revisão explícita dos precedentes Katsman, Rahimi, Luan, Lee e demais trabalhos, inclusive um estudo biológico que utiliza conjuntos de 25 controles por família. Acrescentadas referências sobre dependência atributo/topologia e instabilidade prevista por modelos. A contribuição é apresentada sem reivindicar primeiro uso das três referências, da aleatorização ou da identidade aritmética. V6 preserva o cálculo de probabilidade condicional, limiar binário e testemunha de oito nós de mesmo grau. A nova seção V7 distingue a sensibilidade algorítmica da afirmação matemática. O artigo conserva a conclusão negativa do seletor.

**Risco residual:** contribuição incremental em relação à literatura especializada; a teoria tem hipóteses restritivas e não é um teorema sobre F1. Um revisor pode pedir um método de seleção mais forte ou uma prova mais geral. Não prometer isso como se já existisse.

## Revisor 2 — rigor experimental e estatístico

**Parecer:** V6 tem uma única semente neural por perfil e busca pequena. A sobreposição de partições, reutilização de controles e natureza não representativa do painel impossibilitam interpretar cada caso como observação independente. É preciso testar se os sinais sobrevivem à inicialização e a uma busca maior, sem olhar o teste.

**Resposta:** V7 congela 17 unidades grafo/modelo na primeira máscara publicada, cinco sementes, mesmas condições de aresta/representação e duas grades aninhadas. A seleção é feita por F1 de validação e, em empates, a entropia cruzada. As previsões de validação de todos os candidatos e as duas previsões selecionadas de teste são preservadas. Os resultados separam caso-semente, média da unidade, reversão em todas as sementes, e efeitos práticos de 1/5 pp. Intervalos t condicionais e bootstrap por identidade de grafo são descritos sem inferência populacional. V5, V6 e V7 são avaliadas em blocos separados.

**Risco residual:** primeira máscara só para V7, cinco sementes pequenas, dois controles fixos por família nas arquiteturas neurais, grade comum mas não otimização abrangente. Não estima simultaneamente variabilidade de máscara, inicialização e randomização. Nenhuma alegação de equivalência entre modelos, significância universal, ou representatividade do conjunto de grafos.

## Revisor 3 — arquitetura, artefatos e redação

**Parecer:** é essencial separar ablação interna de uma arquitetura de comparação com MLP independente de grafo. A rastreabilidade precisa funcionar fora do ambiente inicial. A preparação editorial deve ter autoria, contribuições, licenças e declaração de uso de IA verificáveis.

**Resposta:** uso de classes de GPR-GNN, SGFormer e c-IGNN fixadas em commits e versões, com MLP comparável; ablação de arestas explícitas do SGFormer não desativa atenção global. V7 preserva as grades antigas como prefixo e verifica o perfil escolhido em cada semente. Há código de restauração com SHA-256, testes automatizados, auditoria com máscaras e rótulos originais, e reexecuções em processos separados com caches isolados. O workflow CI inclui uma reprodução de fixture MLP a partir de arquivos de entrada fixados. O manuscrito inclui declaração transparente de assistência por ChatGPT na seção de metodologia e nas declarações.

**Risco residual:** a reprodução independente por pesquisador humano ainda não ocorreu, não há experiência multi-ambiente ampla para todas as arquiteturas e a licença de reuso não foi concedida. Autores, ordem, contribuições, ORCID, instituição, financiamento, conflitos, direitos e formato exigido pelo portal devem ser confirmados. Não submeter declarações provisórias, nem apresentar o rascunho como artigo aceito.

## Decisão simulada

Cientificamente, é uma versão de revisão final com uma narrativa mais defensável e evidência incremental explícita. A decisão real é do editor e dos revisores. A revisão humana independente, especialmente da demonstração, da novidade e do código/resultados, permanece indispensável antes da submissão.

A opção editorial recomendada é KAIS na modalidade tradicional sem APC; a elegibilidade deve ser confirmada pelo autor. Ver https://link.springer.com/journal/10115/how-to-publish-with-us e https://link.springer.com/journal/10115/submission-guidelines. Consultadas em 2026-12-30.

## Evidência verificada da resposta (após execução)

- R2: 85/85 casos completos, 2.490/2.490 ajustes e 535 condições auditadas. Grade ampliada: 2/17 e 2/17 reversões estritas pelas médias das sementes (grau/contagem), contra 2/17 e 2/17 na restrita. Persistência nas cinco sementes: 0/17 e 0/17; acima de 5 pp nas duas margens e nas cinco sementes: 0/17 e 0/17. A robustez não se estende automaticamente a outras máscaras ou outros controles.
- R3: 107/107 previsões de teste e 107/107 de validação da grade restrita com semente 42 reproduziram exatamente V6; desvio absoluto máximo no F1 de teste de 0.000000 pp. Duas reexecuções locais independentes de processo coincidiram com o arquivo; 37 testes locais passaram. A auditoria foi executada sobre rótulos/máscaras originais e os arquivos foram empacotados, restaurados e conferidos por SHA-256.
- R1: a evidência V7 é incremental e não cria uma rede neural inédita. A relevância do artigo depende de o editor/avaliador considerar suficiente a combinação de mecanismo, magnitude, controles pareados e resultados negativos de seleção.

A execução independente em CI deve ser verificada no histórico do workflow; não confundir a validação automática com replicação por outro grupo.

**Implicação do resultado negativo:** nenhuma unidade apresenta reversão estrita nas cinco sementes na grade ampliada, e nenhuma das 85 observações individuais excede as duas margens de 5 pp nessa grade. As médias revertem em SGFormer/Actor e SGFormer/Texas, enquanto na restrita eram MLP/Actor e SGFormer/Texas. Não interpretar repetição da V6 como prova de estabilidade do fenômeno. Um revisor real pode considerar que a conclusão ficou estreita demais para a revista, apesar do protocolo mais rigoroso. O caso de sobreposição de cache de Texas/c-IGNN 44 teve uma reexecução limpa adicional com resultado idêntico; ver V7_EXECUTION_NOTE.md.
