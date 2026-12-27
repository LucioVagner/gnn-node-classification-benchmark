# Entenda seu artigo do zero

Este guia acompanha o artigo reconstruído com 605 avaliações reais e verificadas. A versão histórica é distinta da nova. A ideia é que você consiga explicar o problema, defender o experimento e entender o próprio código, sem decorar expressões.

## 1. O que é machine learning?

Na programação convencional você escreve regras. Em C, se quiser classificar um aluno segundo uma média, pode usar `if (media >= 7)`. Na prática científica, nem sempre conseguimos escrever regras boas à mão. Um programa poderia aprender padrões a partir de exemplos rotulados.

Imagine ensinar um computador a reconhecer se um artigo é sobre robótica, segurança ou aprendizado de máquina. Mostramos textos com a categoria correta. O algoritmo descobre regularidades e tenta prever categorias de textos que não receberam rótulo.

- **Amostra:** um exemplo, como um artigo.
- **Features (atributos):** informações de entrada, como ocorrência de palavras.
- **Label (rótulo):** resposta correta, por exemplo, Robótica.
- **Modelo:** função parametrizada que fornece uma previsão.
- **Treinamento:** ajuste dos parâmetros para aprender a tarefa.
- **Inferência:** aplicar o modelo treinado para prever.
- **Generalização:** acertar exemplos que não foram usados para ajustar o modelo.

O modelo não "entende" como um humano. Aprende padrões numéricos que podem funcionar ou falhar em outros dados.

## 2. Tipos de aprendizado

Supervisionado: exemplos possuem rótulos de treinamento (como artigos classificados por tema).

Não supervisionado: aprende estruturas em entradas sem rótulos (Node2Vec aprende vetores de nós sem conhecer temas).

Semissupervisionado: poucos rótulos, muitos nós não rotulados; o modelo utiliza informações de todo o grafo para auxiliar a previsão.

O estudo combina os dois: GCN e GraphSAGE treinam a partir de poucos rótulos em um grafo conhecido; Node2Vec forma representações sem rótulos, depois um classificador supervisionado aprende as classes.

## 3. Grafos e seus dados

Um grafo é G=(V,E). V são nós; E são relacionamentos. Uma rede de artigos é natural:

- nó A: artigo sobre robótica;
- nó B: artigo sobre robótica;
- nó C: artigo sobre segurança;
- ligação A–B: um cita o outro;
- ligação A–C: outra citação.

Uma ligação não significa necessariamente que os temas são iguais.

Em C você poderia implementar por vetor de listas de vizinhos. Python/PyG usa `edge_index`, uma lista de pares de índices. Por exemplo, duas ligações bidirecionais A–B e A–C podem ser representadas como (0,1), (1,0), (0,2), (2,0). Este desenho esparso evita uma matriz N×N quase toda vazia.

A matriz A é a adjacência: A[i,j] = 1 se há conexão (ou peso). D é a diagonal de graus (número de vizinhos). X tem uma linha por nó e uma coluna por atributo. y tem uma classe por nó. Cora contém 2.708 nós, 7 classes, 1.433 atributos. CiteSeer contém 3.327 nós, 6 classes, 3.703 atributos. PubMed contém 19.717 nós, 3 classes, 500 atributos.

As contagens de arestas do PDF diferem do notebook; usar contagens efetivas do carregador e explicitar convenção.

## 4. A tarefa: classificação de nós

Desejamos atribuir tema a cada nó de uma única rede. Se um artigo tem poucas palavras informativas, a lista de artigos que ele cita pode ajudar. Um nó de teste tem atributos e ligações conhecidos, mas seu rótulo fica reservado.

No protocolo novo, cada uma das cinco divisões aleatórias separa 20 artigos rotulados por classe no treinamento (Cora: 7×20 = 140), 500 para validação e 1.000 para teste. Os outros nós continuam presentes no grafo, mas não contribuem com rótulos supervisionados.

Não é classificação de arestas (prever se existe relação), nem classificação de grafos inteiros, nem previsão temporal.

## 5. Redes neurais

Imagine uma função que transforma atributos em escores. Uma camada calcula uma combinação ponderada dos dados, como:

z = x1*w1 + x2*w2 + b

Uma ativação como ReLU deixa passar valores positivos e transforma negativos em zero. Com várias unidades e camadas, a rede aprende combinações mais flexíveis.

- Input dimension: número de atributos.
- Hidden dimension: tamanho da representação intermediária; o estudo reconstruído usa 32 neurônios.
- Output dimension: número de classes.
- Loss: mede discordância entre previsão e rótulo.
- Backpropagation: calcula gradientes que informam como alterar os parâmetros.
- Adam: algoritmo de atualização de pesos.
- Learning rate: tamanho das atualizações, originalmente 0,01.
- Weight decay: penalização de pesos grandes (regularização).
- Dropout 0,5: durante o treinamento, zera aleatoriamente parte das ativações para reduzir overfitting.
- Época: uma passagem de treinamento; no novo estudo, máximo 150.
- Early stopping: interrompe após 20 épocas sem melhora de validation loss, restaura o melhor checkpoint.

Softmax transforma os escores (logits) em probabilidades que somam 1. O novo código passa logits para cross-entropy, que combina log-softmax e negative log-likelihood de forma numericamente estável.

## 6. GNN: redes neurais em grafos

Uma rede comum (MLP) vê cada artigo isolado. Uma GNN recebe a vizinhança. O princípio de **message passing** é agregar sinais de vizinhos e atualizar a representação do próprio nó.

Exemplo: A tem uma feature 2 e vizinhos B=4 e C=0. Uma média simples incluindo A dá (2+4+0)/3=2. O modelo aprende como transformar essas informações para separar classes.

Uma camada vê vizinhos a um salto; duas camadas podem alcançar vizinhos a dois saltos. Mais camadas não garantem melhora: propagação demais pode apagar diferenças (oversmoothing), somar ruído ou dificultar treinamento.

## 7. GCN (Graph Convolutional Network)

Convolução em grafo = agregar informações dos vizinhos de forma normalizada e aprender uma transformação. Na fórmula do artigo:

A_tilde = A + I (auto-loops para incluir o próprio nó).
D_tilde = graus depois dos auto-loops.
A_hat = D_tilde^(-1/2) A_tilde D_tilde^(-1/2).
H_next = ReLU(A_hat H W).

Leia da direita para esquerda ou de forma associativa: H são representações atuais (X na primeira camada); W são pesos aprendidos; A_hat agrega/pesa vizinhança; ReLU introduz não linearidade. A normalização ajuda a controlar contribuição em função dos graus, não garante que todos os vizinhos tenham peso igual.

GCN classifica nós usando conteúdo de cada artigo e contexto estrutural. O original usa duas camadas.

## 8. GraphSAGE (Graph Sample and Aggregate)

A ideia é aprender uma função que agrega informação de vizinhos, em vez de manter um vetor ajustável separado para cada nó. Na variante mean, calcula-se uma média da vizinhança e combina-se com os atributos do próprio nó.

Equivalente conceitual: h_new = W_self h_self + W_neighbor mean(h_neighbors), depois ativação.

O método original pode amostrar vizinhos e produzir representações de novos nós a partir das features e do grafo disponível. Aqui o experimento usa todos os nós em full-batch. Não demonstra desempenho indutivo ou eficiência de amostragem.

## 9. Node2Vec

Node2Vec ignora atributos para criar um embedding (vetor numérico compacto) a partir das conexões. Uma caminhada é uma sequência de nós conectados: A → B → A → C.

Muitas caminhadas formam sequências, como frases. O Skip-Gram (conhecido do Word2Vec) ajusta vetores para que nós que aparecem em contextos parecidos tendam a ter representações relacionadas.

- d: dimensão do vetor, originalmente 64.
- walk_length: quantidade máxima de nós na caminhada, originalmente 20.
- num_walks: caminhadas iniciadas por nó, 5 no estudo novo.
- window: vizinhança de contexto em uma caminhada, originalmente 10.
- p: controla preferência por retornar ao nó anterior.
- q: controla exploração local vs afastamento.
- p=q=1: caminhada não enviesada. Essa escolha é análoga à estratégia de caminhada do DeepWalk.
- epochs: número de passagens pelo corpus de caminhadas (3 no estudo novo).
- workers: paralelismo; usar 1 facilita reprodução.

Node2Vec gera Z, não prevê classes diretamente. Um modelo de classificação precisa receber Z depois. Se também concatenarmos X e Z, conseguimos comparar quanto vale cada fonte de informação.

Um novo nó sem embedding não é automaticamente classificável: pode requerer nova representação. Não devemos afirmar que embeddings são mais baratos ou mais fáceis de escalar sem medição.

## 10. Classificadores tradicionais

**Random Forest:** um conjunto de árvores de decisão treinadas com amostras/regras aleatórias; a floresta vota nas classes. Exemplo: várias árvores consideram diferentes dimensões e ajudam a reduzir instabilidade.

**SVM (Support Vector Machine):** procura fronteira de decisão que separa classes com margem. Kernel RBF permite fronteiras não lineares.

**HistGradientBoosting:** árvores treinadas em sequência para corrigir erros/gradientes do conjunto anterior, usando histogramas para eficiência.

**XGBoost:** outra implementação de gradient boosting em árvores, com regularização e controles de treinamento.

**Regressão logística:** modelo linear de classificação; apesar do nome, produz probabilidades de classes.

**MLP:** rede neural sem mensagens sobre o grafo. Ajuda a estimar se atributos por si só bastam.

**SGC:** simplificação em que propagação por grafo é pré-calculada e um classificador linear aprende a partir da representação suavizada.

## 11. Métricas

Accuracy = número de previsões corretas / número de nós de teste.

Precision da classe C = previsões C corretas / todas as previsões C.

Recall da classe C = previsões C corretas / todos os casos verdadeiros C.

F1 = 2 × precision × recall / (precision + recall).
Macro-F1 = média aritmética dos F1 por classe, pesando classes igualmente.

Uma accuracy alta pode esconder uma classe rara. Exemplo: 95 exemplos da classe A e 5 da classe B. Se o modelo diz "A" em todos os 100, accuracy é 95%, mas recall de B é 0. Macro-F1 penaliza isso. A matriz de confusão mostra categorias reais vs previstas, permitindo descobrir confusões.

Desvio-padrão entre seeds mede dispersão observada. Intervalos e teste estatístico exigem definir unidade de replicação: 10 seeds no mesmo grafo/máscara não são 10 grafos independentes. Um p-valor pequeno não mede importância prática nem garante o desempenho em outros dados.

## 12. O que realmente mudou na pesquisa

O título novo é **When Do Edges Help? Separating Smoothing Benefit from Edge-Arrangement Signal in Label-Scarce Node Classification**.

Tradução: Quando as arestas ajudam? Separando o benefício da suavização do sinal da organização das arestas na classificação de nós com poucos rótulos.

A pergunta anterior era essencialmente “qual algoritmo acerta mais?”. A nova pergunta é mais científica: quando usar as relações reais ajuda e quando o modo de usar essas relações atrapalha? E como separar as duas coisas?

O exemplo mais simples: você quer classificar artigos como Robótica ou Segurança. Se um artigo de Robótica cita outros de Robótica, a vizinhança parece ajudar. Mas ele também pode citar Segurança, Estatística ou Eletrônica. Se você mistura tudo sem distinguir, pode apagar justamente a informação que identificava o artigo.

### A experiência controlada

Imagine quatro pesquisadores e três experiências:

1. Um usa somente as palavras do artigo (Raw, sem grafo).
2. Outro faz duas agregações sobre os vizinhos reais (Hop2).
3. O terceiro usa a mesma agregação, mas troca os vizinhos aleatoriamente sem mudar quantos vizinhos cada artigo possui (Rewire).
4. O quarto mantém as palavras originais e junta as informações agregadas de um e dois saltos (Concat).

Todos recebem os mesmos artigos de treino, as mesmas classes, os mesmos nós de teste e a mesma família de classificador no diagnóstico principal: regressão logística. Isso permite separar o efeito da representação do efeito do algoritmo.

### O que é preservar os graus?

Se A liga a B e C liga a D, substituímos essas duas arestas por A-D e C-B. Cada nó continua com exatamente a mesma quantidade de vizinhos. O grafo mantém número de nós e arestas, mas troca **quem** é vizinho de quem.

A repetição de trocas elimina grande parte da organização original. Esse controle é mais informativo do que simplesmente apagar todas as arestas, porque não reduz artificialmente a quantidade de vizinhos. Entretanto, ele muda comunidades, distâncias, relações entre rótulos e outras propriedades. Não podemos afirmar que mede causalmente só a homofilia.

## 13. Compreendendo a inovação, em três números

Pense no CiteSeer. O diagnóstico com regressão logística e escolha de regularização na validação encontrou estes valores médios de Macro-F1:

| Representação de entrada | Macro-F1 |
|---|---:|
| Raw (atributos originais) | 50,67% |
| Hop1 (uma propagação) | 56,64% |
| Hop2 (duas propagações) | 47,25% |
| Rewire5-s42 (duas propagações em grafo com arestas trocadas) | 18,75% |
| Concat (atributos originais + uma e duas propagações) | 48,82% |

Agora calcule duas diferenças:

**B = Hop2 − Raw = 47,25 − 50,67 = −3,42 pontos percentuais.**

A suavização em duas etapas piorou a capacidade de classificação comparada aos atributos originais.

**E = Hop2 − Rewire = 47,25 − 18,75 = +28,50 pontos percentuais.**

As arestas reais foram muito melhores que as aleatórias mantendo o grau!

Isso não é contradição. Significa que a organização real tem informação útil para aquela operação, mas duas etapas de mistura não superaram o sinal dos atributos originais. Uma etapa funcionou melhor.

O terceiro contraste é C = Concat − Hop2. Ele pergunta se manter a informação original e a de um salto junto com a de dois saltos ajuda comparado a usar somente dois saltos. É uma comparação prática, não prova isolada de causalidade, porque também aumenta a dimensão.

Na figura contrast_map.png, o eixo horizontal é B e o vertical é E. Cada ponto claro é uma divisão treino/teste, o ponto maior é a média e as barrinhas indicam um desvio-padrão. Zero é a linha de referência. CiteSeer está à esquerda e acima: pior que atributos, melhor que grafo aleatório. Essa distinção é o núcleo científico do novo trabalho.

## 14. Os cinco conjuntos de dados

| Dataset | Nós | Arestas sem duplicar | Classes | Homofilia de aresta |
|---|---:|---:|---:|---:|
| Cora | 2.708 | 5.278 | 7 | 80,997% |
| CiteSeer | 3.327 | 4.552 | 6 | 73,765% |
| PubMed | 19.717 | 44.324 | 3 | 80,239% |
| Roman-empire | 22.662 | 32.927 | 18 | 4,689% |
| Amazon-ratings | 24.492 | 93.050 | 5 | 38,038% |

Cora, CiteSeer e PubMed: redes de citações. Roman-empire: grafo de palavras em texto e relações linguísticas. Amazon-ratings: grafo de produtos, com rótulos relacionados a avaliação dos produtos. Os dois últimos trazem estruturas diferentes de redes de citação.

**Homofilia**: proporção de arestas cujos nós rotulados têm a mesma classe. Se 80 de 100 conexões unem nós da mesma classe, h=0,80. **Heterofilia**: conexões entre classes diferentes. Não é uma regra universal sobre o sucesso do GNN. No Roman-empire, por exemplo, a rede possui baixa homofilia, mas GraphSAGE funciona relativamente melhor que GCN porque pode aprender transformações distintas do nó e dos vizinhos. É uma interpretação compatível com os dados, não demonstração causal do mecanismo.

CiteSeer tinha 15 nós sem rótulos verdadeiros que a biblioteca convertia artificialmente para classe zero por argmax. Descobrimos isso no código-fonte do leitor de dados e nos índices oficiais. Foram excluídos das partições supervisionadas; permanecem como nós não rotulados na rede. A primeira bateria de CiteSeer foi invalidada e inteiramente repetida.

## 15. O que foram as 605 avaliações

A unidade reportada é uma combinação de dataset, partição, método e configuração, avaliada no teste. Não são 605 datasets, nem 605 testes de significância.

| Experimento | Contagem |
|---|---:|
| Principal: 5 datasets × 5 splits × 10 métodos | 250 |
| Rótulos: 5 datasets × 3 splits × 3 métodos × 2 outros orçamentos | 90 |
| Diagnóstico: 5 datasets × 5 splits × 7 representações | 175 |
| Robustez: 5 datasets × 3 splits × 3 modelos × 2 perfis | 90 |
| Total | 605 |

A cada split novo, reservamos 500 nós de validação e 1.000 de teste. Os restantes são candidatos a 20 nós de treino por classe. Em Cora, 7 × 20=140 rótulos de treino. Em Roman-empire, 18 × 20=360. Cada método usa a mesma máscara naquele split. Os experimentos com 5/20/50 rótulos mantêm os mesmos nós de validação e teste; os exemplos do treino menor fazem parte do maior.

Existem 500 rótulos de validação. Logo, a expressão “poucos rótulos” refere-se aos rótulos de treinamento, não a toda anotação necessária. Não esconda essa limitação.

### Seeds e repetibilidade

Seed é a semente que torna uma sequência pseudoaleatória reproduzível. Usamos 2027–2031 para as divisões de dados e 42 como seed principal de treinamento. A robustez compara seed 43 e outro perfil de dropout/taxa de aprendizagem nos três primeiros splits. A repetição independente do Cora reproduziu 50 avaliações e todas as previsões, sem divergências.

### Hiperparâmetro

Peso de uma rede é aprendido. Hiperparâmetro é uma escolha anterior ao treinamento (largura, dropout, regularização, taxa de aprendizagem). No diagnóstico, comparamos C=0,01; 0,1; 1; 10 da regressão logística, selecionando o que produziu o maior Macro-F1 na **validação**, nunca no teste. Os outros experimentos principais têm parâmetros fixos: não são uma comparação de modelos perfeitamente otimizados.

## 16. Resultados centrais do artigo

Macro-F1 médio, em %. Lembre-se: não é accuracy.

| Modelo | Cora | CiteSeer | PubMed | Roman-empire | Amazon-ratings |
|---|---:|---:|---:|---:|---:|
| Features-LogReg | 47,74 | 50,19 | 65,34 | 39,17 | 19,48 |
| Features-RF | 56,63 | 55,98 | 68,89 | 40,27 | 19,05 |
| MLP | 51,32 | 52,78 | 70,16 | 40,75 | 17,24 |
| GCN | 77,71 | 64,82 | 76,62 | 23,22 | 19,46 |
| GraphSAGE | 75,84 | 61,41 | 74,22 | 46,68 | 18,54 |
| SGC-LogReg | 66,56 | 46,96 | 75,22 | 23,76 | 21,31 |
| Walk-RF | 68,88 | 46,97 | 69,77 | 5,31 | 21,40 |
| Fusion-RF | 71,14 | 53,13 | 75,70 | 40,61 | 19,32 |
| GCN-Rewired | 26,55 | 24,41 | 56,43 | 23,70 | 15,05 |
| SGC-Rewired | 18,32 | 18,97 | 48,60 | 23,48 | 18,29 |

GCN teve a maior média nas três redes de citação entre as configurações comparadas. O melhor método em Roman-empire foi GraphSAGE. No Amazon-ratings todos os métodos ficaram com Macro-F1 baixo; Walk-RF e SGC ficaram próximos, mas isso não prova que são equivalentes.

O artigo antigo sugeria competitividade de Node2Vec+RF em PubMed. O novo achado: Walk-RF sozinho ficou em 69,77%, e Fusion-RF (atributos e embedding) em 75,70%, bem próximo da média 76,62% de GCN. A comparação agora separa a fonte de informação.

## 17. O código: leia nessa ordem

1. **benchmark/data.py**: carrega os grafos, corrige rótulos ausentes, cria máscaras e calcula estatísticas.
2. **scripts/run_study.py**: constrói a matriz de adjacência, normaliza os pesos, troca arestas sem mudar graus, calcula embeddings, treina classificadores e redes.
3. **scripts/run_diagnostic.py**: executa a análise das representações com a mesma família de classificador.
4. **scripts/run_neural_robustness.py**: repete modelos com outra seed/configuração.
5. **scripts/summarize_study.py** e **scripts/verify_robustness.py**: conferem máscaras, recalculam métricas de predições gravadas, geram CSVs e figuras.
6. **scripts/plot_contrast.py**: visualiza os dois contrastes.
7. **scripts/make_manuscript_tables.py**: insere os resultados verificados no LaTeX.
8. **tests/test_study.py** e **tests/test_core.py**: verificam modelos e propriedades em exemplos pequenos. Os testes não são o mesmo que as avaliações científicas.

Cada arquivo NPZ em results tem cinco arrays: train (índices de treino), val (índices de validação), test (índices de teste), truth (rótulos verdadeiros no teste) e prediction (classes previstas). O JSON correspondente registra métricas e configuração. A verificação recalcula o Macro-F1 e a accuracy de cada registro.

Em C, pense em uma máscara como um vetor booleano de tamanho n. Se train[i] for verdadeiro, o rótulo daquele nó entra na função de perda. O índice pode existir no grafo mesmo quando train[i]=falso. A estrutura relacional não é secreta, o rótulo de teste é.

## 18. O que você precisa saber para defender o artigo

**Por que não basta dizer que GCN é melhor?** Porque ele teve melhor média em determinados datasets e condições. Em Roman-empire, GraphSAGE foi melhor, e uma MLP sem grafo superou GCN.

**Por que usar um grafo reordenado?** Para comparar o benefício da distribuição real de vizinhos com uma configuração que possui o mesmo grau de cada nó.

**Qual é a limitação mais importante?** Só cinco grafos e configurações restritas; não testamos todos os modelos, arquiteturas, dados, hiperparâmetros ou regimes. Os splits podem ter nós repetidos entre si. É um diagnóstico do protocolo, não prova universal.

**O artigo prova que um método é mais rápido?** Não. Há logs de tempo, mas alguns processos rodaram juntos e os embeddings foram reaproveitados. Não usamos esses tempos para sustentar superioridade de custo. Precisaríamos de uma experiência serial controlada, medindo tempo, memória e inferência.

**O estudo foi aprovado?** Ainda não; está reconstruído, executado e preparado para revisão dos autores. Nenhum periódico foi submetido e não há garantia de aceitação.

**Como explicar em um minuto?** “Meu trabalho analisa a classificação de nós em grafos com poucos rótulos de treinamento. Comparamos modelos que usam atributos, topologia e ambos, sob as mesmas divisões. A contribuição é separar duas perguntas: se a organização real das arestas importa e se a suavização melhora a previsão comparada aos atributos originais. Em CiteSeer descobrimos que as arestas reais ajudam muito em relação a arestas reorganizadas, mas duas agregações ainda ficam abaixo dos atributos sem grafo. Isso mostra que o modo de explorar o grafo importa. Fizemos 605 avaliações, guardamos predições e máscaras e documentamos as limitações.”

### Ordem recomendada para estudar sem decorar

1. Machine learning: o que são dados, rótulos, treino, validação e teste.
2. Classificação, loss, probabilidades, accuracy e Macro-F1.
3. Grafos: matriz de adjacência, grau, vizinhança, homofilia.
4. MLP, GCN, GraphSAGE e SGC.
5. Embedding, passeio aleatório, RF e regressão logística.
6. Contrastes B/E/C, tabelas e gráficos do artigo.
7. Execute o replay de Cora e leia os arquivos de resultados.

No final você deve ser capaz de explicar **por que a organização do grafo e o uso dessa organização são perguntas diferentes**, e por que não se deve atribuir causalidade ao controle.

