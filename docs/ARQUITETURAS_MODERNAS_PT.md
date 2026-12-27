# Entendendo a extensão experimental do artigo

## O problema original

Um grafo consiste em nós (entidades) e arestas (relações). Em uma rede de artigos, cada nó é um artigo, suas características podem ser palavras do texto e suas arestas indicam citações. Classificação de nós é prever a categoria de cada artigo. O treinamento recebe apenas 20 exemplos rotulados por classe. A validação tem 500 exemplos e o teste tem 1.000, sempre separados; por isso o trabalho fala de poucos rótulos de treinamento, e não de poucos rótulos totais.

**Homofilia:** tendência de vizinhos pertencerem à mesma classe. Em uma rede homofílica, misturar informações dos vizinhos pode ajudar. Em uma heterofílica, vizinhos podem ser de categorias diferentes; misturar indiscriminadamente pode apagar o que torna um nó distinguível.

## Como os novos modelos funcionam

- **GPR-GNN (2021):** antes da propagação, uma rede neural transforma a descrição do nó em escores de classe. O modelo considera a informação do próprio nó e a informação propagada por até cinco passos, aprendendo o peso de cada distância. Esses pesos podem ser negativos; isso é importante quando vizinhos não se parecem com o nó.
- **SGFormer (2023):** combina a informação de vizinhos com atenção global, que considera atributos de todos os nós. Para isso, utiliza uma fórmula que evita montar uma matriz quadrada com todos os pares de nós. A implementação avaliada é compacta, com uma camada de atenção e uma ramificação de GCN.
- **c-IGNN (2025):** mantém separadas as informações do nó e de vizinhos a diferentes distâncias. Aplica uma transformação distinta a cada uma delas e combina os resultados. Assim, não obriga toda a informação a passar pelo mesmo filtro.

## Por que não comparar números de outros artigos?

Os autores originais podem utilizar outros conjuntos de treinamento, validação e teste, outros hiperparâmetros e outra métrica. Copiar números de tabelas publicadas e colocá-los lado a lado com os nossos seria uma comparação inadequada. Implementamos versões compactas a partir das equações dos artigos e treinamos as três no mesmo protocolo.

## Como a escolha acontece

Cada modelo recebe duas configurações: dropout 0,5 com taxa de aprendizado 0,01; ou dropout 0,25 com taxa 0,005. A validação escolhe a configuração com menor erro de entropia cruzada. O teste não decide a configuração. Cada arquitetura tem particularidades que poderiam ser ajustadas em uma busca maior: o objetivo aqui é uma comparação controlada, não o melhor resultado mundial possível.

## Dois tipos de diferença

1. **Modelo com grafo − MLP:** o quanto o modelo com grafo supera ou perde para a rede neural que só recebe atributos. Como as arquiteturas são diferentes, não é uma medida isolada do efeito das arestas.
2. **Modelo original − modelo com grafo reconfigurado:** o quanto as conexões reais ajudam sobre conexões aleatorizadas que preservam o número de vizinhos de cada nó. Fazemos esse controle também para GPR-GNN e c-IGNN.

A comparação com a regressão logística original continua sendo a evidência mais controlada para a diferença entre usar atributos, propagar atributos e alterar a disposição das arestas.

## O que não devemos afirmar

Não demonstramos superioridade geral de nenhuma arquitetura, não avaliamos um sistema em produção e não usamos os repositórios oficiais dos três novos modelos. As divisões são as mesmas da pesquisa anterior, portanto não são um conjunto independente novo de teste. A análise não comprova que o artigo será aceito. É necessário validar a autoria, revisão humana dos experimentos, licenças e depósito final antes de submeter.

## Referências principais

- Chien et al., ICLR 2021: https://arxiv.org/abs/2006.07988
- Wu et al., NeurIPS 2023: https://doi.org/10.52202/075280-2826
- Gu et al., NeurIPS 2025: https://doi.org/10.52202/085713-1701

## Resultados efetivamente medidos

Macro-F1 média em porcentagem (cinco divisões por conjunto):

| Modelo | Cora | CiteSeer | PubMed | Roman-empire | Amazon-ratings |
|---|---:|---:|---:|---:|---:|
| MLP | 51.3 | 52.8 | 70.2 | 41.0 | 17.5 |
| GCN | 77.8 | 64.8 | 76.6 | 23.2 | 19.5 |
| GraphSAGE | 75.8 | 61.4 | 73.9 | 46.7 | 18.4 |
| GPR-GNN | 80.1 | 65.2 | 78.3 | 35.9 | 18.2 |
| SGFormer | 72.2 | 59.7 | 75.6 | 42.2 | 17.8 |
| c-IGNN | 76.2 | 63.1 | 75.9 | 42.0 | 10.7 |

O GPR-GNN foi o melhor entre os seis modelos neurais testados nos três conjuntos de citação (Cora, CiteSeer e PubMed), embora algumas diferenças sejam pequenas e não provem superioridade estatística. No Roman-empire, GraphSAGE permaneceu superior em média. No Amazon-ratings, o c-IGNN obteve desempenho inferior ao da MLP e o embaralhamento preservando graus não mudou a média do c-IGNN nas configurações selecionadas.

O padrão citado no trabalho original (arestas reais ajudam frente às aleatorizadas, mas a suavização tem desempenho inferior aos atributos brutos) não se repetiu como média nos dois novos modelos adaptativos testados com o controle. Isso é um resultado válido e delimita a conclusão original: não se pode generalizar o efeito de um operador fixo para todas as arquiteturas modernas.

Foram 200 registros selecionados na extensão: 70 reaproveitados, 130 previsões novas, incluindo 125 dos três modelos acrescentados. Os 280 novos treinamentos de candidatos não representam 280 avaliações independentes de teste. Os 17 testes automatizados passaram, com três reexecuções Cora exatas.
