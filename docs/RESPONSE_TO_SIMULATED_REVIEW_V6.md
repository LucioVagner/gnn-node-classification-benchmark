# Resposta V6 a três pareceres simulados

Esta revisão não representa parecer real da KAIS. Os comentários são critérios de avaliação simulados para melhorar o manuscrito antes de submetê-lo. Nenhum deles garante aceite.

## Revisor 1 — originalidade e fundamentação científica

**Crítica:** a identidade E = B + L é aritmética elementar; medir uma discrepância não basta para uma contribuição teórica.

**Resposta:** a V6 demonstra a probabilidade condicional de classificação correta no modelo gaussiano de protótipos, deriva um limiar exato para duas classes e constrói dois grafos 3-regulares de oito vértices em que a representação raw vence a observada, que vence o controle. Isso fornece um mecanismo explícito de trade-off entre mistura de sinal e redução de ruído, distinto de apenas reescrever a diferença de pontuações. Em 96 grafos gerados após o congelamento do protocolo, a verificação Monte Carlo apresentou erro absoluto médio de 0,233 pp. Os 22/96 e 21/96 casos de reversão são relatados, inclusive a ausência de reversões acima de 5 pp nos dois contrastes. A revisão também distingue o trabalho de estudos sobre CSBM, suavidade, homofilia, necessidade de grafos e avaliação de benchmarks.

**Pendência honesta:** a teoria é condicional, para um filtro fixo não negativo e ruído independente; não é um teorema sobre macro-F1 ou GNNs treinadas, nem uma prova para uma média de grafos randomizados. A contribuição teórica incremental ainda pode ser considerada limitada por um revisor que espere um método novo de seleção de arquiteturas. Não reivindicamos prioridade universal.

## Revisor 2 — metodologia experimental e validade externa

**Crítica:** os resultados V5 concentram-se em partições de poucos rótulos, poucos controles efetivos em alguns experimentos, e grafos previamente utilizados; a robustez com partições publicadas é insuficiente.

**Resposta:** protocolo V6 versionado antes dos resultados, com três novas identidades reais (Actor, Texas e Chameleon-filtered), máscaras publicadas fixadas, comparação entre 12 randomizações por família para LR, duas por família para MLP e cada classe de arquitetura original. O modelo é selecionado apenas na validação, métricas são verificadas contra rótulos e máscaras de origem, todos os resultados são mantidos. A extensão apresenta separadamente as magnitudes de B/E e os limiares de 1 e 5 pontos, dispersões e sensibilidade ao tamanho do conjunto de controles. Para Texas, o conjunto completo de classes permanece na métrica, mesmo quando uma classe não aparece no treino. Os resultados V6 não são somados aos casos V5 para estimar prevalência.

**Pendência honesta:** as partições publicadas não são estatisticamente independentes, os conjuntos de dados são pequenos e heterogêneos, e os modelos neurais usam busca e semente limitadas; os controles não formam necessariamente uma distribuição de randomização uniforme. Não há generalização populacional nem equivalência entre os domínios dos grafos.

## Revisor 3 — arquitetura, reprodutibilidade e relevância para a revista

**Crítica:** as comparações modernas precisam testar o mesmo conjunto de nós e controles; o artigo deve fornecer resultados rastreáveis e evitar apresentar uma corrida de acurácia.

**Resposta:** uso das classes originais, com versões de código verificadas, de GPR-GNN, SGFormer e c-IGNN em partições publicadas e condições pareadas. A comparação dentro de cada arquitetura é separada da comparação com MLP somente de atributos. O manuscrito esclarece que a ablação de arestas explícitas de SGFormer não remove seu mecanismo global. As previsões selecionadas, candidatos, máscaras, verificações e tabelas são arquivadas de maneira íntegra. Há 32 testes automatizados e duas reexecuções independentes de fixtures sintéticas. A discussão reconhece que a evidência de controles não melhorou de forma consistente a seleção de modelos na V5.

**Pendência honesta:** a avaliação não reproduz a receita de treinamento publicada de cada método, nem possui múltiplas sementes de inicialização. A reprodução completa independente por outros pesquisadores, verificação de direitos de reuso, autoria, contribuições e demais declarações institucionais deve acontecer antes da submissão.

## Situação editorial

O manuscrito agora tem motivação e mecanismo, protocolo e escopo novos, evidência empírica e análise explícita das limitações. A recomendação é submetê-lo à KAIS apenas após validação autoral independente. Seu escopo inclui aprendizado, mineração e fundamentos computacionais: https://link.springer.com/journal/10115/aims-and-scope. A modalidade por assinatura não cobra APC, conforme https://link.springer.com/journal/10115/how-to-publish-with-us (consultada em 2026-12-30); confirmar elegibilidade e instruções específicas no portal antes de enviar. A página pública de instruções da KAIS, nessa consulta, informou que não havia instruções detalhadas online. Não inventamos percentuais de aceitação ou pareceres oficiais.

## Resultado final verificado

Os 25 arquivos de resultados planejados estão presentes e foram conferidos. Foram 18 casos LR, 11 MLP, 28 casos de arquitetura original, 1.616 ajustes de candidatos (972 LR, 308 MLP, 336 de arquitetura original), sem aviso de convergência LR. Reversões estritas contra controle de grau: 5/18, 3/11 e 4/28, respectivamente; contra controle de contagem de arestas: 5/18, 3/11 e 6/28. Apenas uma reversão de arquitetura original ultrapassa 5 pp nos dois sentidos para cada família de controle, em casos distintos. O relatório mantém os casos negativos. Todos os resultados previstos estão concluídos; a verificação externa e a submissão ainda não ocorreram.
