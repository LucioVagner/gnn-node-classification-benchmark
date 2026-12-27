# Parecer técnico — versão recusada no ENIAC

## Evidência e escopo

Li o PDF anônimo "Predictive Trade-offs Between Graph Neural Networks and Node2Vec-Based Pipelines for Node Classification" e inspecionei o JSON das 33 células do notebook GNNBenchmark_v2.ipynb. Os pareceres do ENIAC não foram fornecidos; portanto, os itens abaixo são problemas identificados, não uma atribuição de motivos reais aos revisores.

## Bloqueadores

1. **Falta o treino das redes:** a célula 14 chama `train_one_run`, mas não há definição dessa função em nenhuma célula. Uma execução do notebook recebido a partir de kernel limpo não reproduzirá os resultados. Os logs sobreviventes não substituem código.
2. **Falta todo o experimento Node2Vec:** o notebook só implementa GCN e GraphSAGE e três baselines de atributos. Não há código de caminhadas, Word2Vec, treinamento sobre embeddings, CSV por execução de Tabela 7 ou ablações das Figuras 4 e 5. A tabela pode ser transcrita para preservar histórico, não validada.
3. **Resultados e fontes de informação não equivalentes:** GNNs recebem X (atributos) e A (estrutura); Node2Vec recebe A. Não é possível atribuir as diferenças exclusivamente à arquitetura. Acrescentar mesmos classificadores com X, Z e [X‖Z] e uma MLP sem arestas.
4. **Custo não medido:** o artigo não registra tempo, memória, hardware com precisão ou custo de pré-processamento. O Node2Vec pode ser caro devido às caminhadas e ao treinamento Skip-Gram; modularidade não demonstra eficiência. O projeto novo registra custos de ajuste, treino selecionado, inferência e RSS.
5. **Originalidade insuficientemente justificada:** GCN, GraphSAGE e Node2Vec foram propostos em 2016–2017, e os dados são antigos. A contribuição não pode ser apenas detectar um vencedor. Priorizar uma pergunta nova e verificável sobre escassez de rótulos, fonte dos sinais, homofilia e fronteira desempenho-custo.
6. **Comparação fixa demais:** o split público testa a variabilidade de otimização, mas 10 sementes não representam 10 conjuntos independentes. Scrutinize splits diferentes com orçamento de rótulos igual, mais de um domínio e avaliação sem escolher hiperparâmetros no teste.

## Outros problemas concretos

- Tabela 1 usa 5.429, 4.732 e 44.338 arestas, mas o notebook imprime 5.278, 4.552 e 44.324 arestas não direcionadas, respectivamente. Pode refletir convenção de deduplicação/versão; registrar fonte, direção, auto-loops e contagem efetiva.
- `np.bincount` da EDA não usa `minlength=num_nodes`, podendo omitir isolados de índices finais. O grau médio não implica que PubMed seja mais denso; densidade divide pelas arestas possíveis e PubMed tem muito mais nós.
- O notebook contém split aleatório `train_rest` (aprox. 65% de treino), ao contrário de 20 rótulos por classe. Sua vantagem não é apenas efeito da partição. O ranking de PubMed inverte: GCN 88,473% vs GraphSAGE 89,800% em accuracy nesse protocolo, de acordo com logs salvos. Isso justifica estudar quantidade de rótulos, não declarar um método universalmente superior.
- O dicionário `_detailed_preds` é indexado por (dataset, model, seed), sem split. O experimento aleatório sobrescreve os registros canônicos antes da célula de matriz de confusão. A Figura 3 precisa ser regenerada com dados vinculados ao split correto. As saídas das células 23–27 não aparecem no notebook fornecido.
- O texto chama o Wilcoxon de "teste t pareado", embora sejam procedimentos distintos. Os p-valores obtidos com diferentes seeds de um mesmo split descrevem inicialização/otimização; não são ampla generalização para grafos. Ajustar multiplicidade e relatar efeitos e incerteza por split.
- Tabelas e narrativa precisam conciliar as baselines: o texto descreve HistGB, RF, XGB e SVM sem grafos, mas o notebook contém LogReg, RF e SVM, uma execução de seed 42. Esses resultados não estão apresentados na seção de resultados do PDF.
- p=q=1 faz caminhadas não enviesadas (análogas a DeepWalk). Não demonstra a utilidade de explorar viés de Node2Vec. Avaliar p/q ou limitar explicitamente a contribuição a essa parametrização. Uma época e dois workers também são escolhas potencialmente frágeis.
- SVM usa preparação dos dados e escalas que precisam constar no protocolo, assim como normalização de atributos, parâmetros de Word2Vec, tratamento de isolados e classes, versões e sistema.
- A avaliação de GraphSAGE é transdutiva, full-batch, com mean. Não testa a promessa indutiva original em novos nós nem amostragem de vizinhança.
- PubMed: o artigo reporta RF+Node2Vec 0,789 vs GCN 0,791 em accuracy, e Macro-F1 0,789 vs 0,788. Diferença numérica pequena não é prova de equivalência. Falta critério de diferença relevante pré-definido e variação pareada verificável.
- A origem das curvas de dimensão e comprimento de caminhada é desconhecida. Não afirmar que houve vazamento sem evidência; verificar se foi usado o teste na seleção ou se a análise era exploratória.
- Citações antigas são adequadas como fundamentos, mas não bastam para justificar lacuna atual. Incluir estudos de avaliação justa, baselines simples e heterofilia.
- A conclusão ainda fala em hardware restrito e implantação embarcada sem medir nenhum recurso. Remover essa extrapolação até haver evidências.

## Resultado preservado

A extração de 60 linhas de resultados por split confirma as médias de accuracy do PDF até o arredondamento. Isso verifica consistência entre log armazenado e tabela; não a execução. Os valores de Macro-F1 nos logs têm quatro casas, e portanto a nova agregação pode divergir ligeiramente.

| Dataset | GCN (accuracy pública) | GraphSAGE (accuracy pública) |
|---|---:|---:|
| Cora | 81,26% | 80,22% |
| CiteSeer | 68,77% | 68,40% |
| PubMed | 79,13% | 76,29% |

## Veredito

Revisão maior. Não submeter esta versão a outra revista. Preserve o artigo antigo, faça a nova experiência e redija a discussão somente após verificar resultados e limitações. Os novos métodos precisam ser confirmados em execução e avaliados pelos autores. Sem a carta de rejeição não podemos saber quais críticas específicas precisam de resposta.
