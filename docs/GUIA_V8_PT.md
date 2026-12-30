# Guia V8 — quando as arestas de um grafo realmente ajudam?

## 1. Comece do zero: machine learning

Machine learning (aprendizado de máquina) é fazer o computador aprender um padrão a partir de exemplos, em vez de programar manualmente todas as regras. Aqui usamos classificação supervisionada: a entrada é um conjunto de dados com atributos (features); o rótulo indica a classe correta. Um modelo aprende com exemplos que têm rótulo conhecido, e depois tenta prever a categoria de exemplos novos.

Em uma rede de artigos científicos, cada artigo pode ser um nó. Palavras ou características do texto são atributos; citações são arestas; assunto científico é o rótulo. Em um grafo de pessoas, os nós podem ser pessoas, arestas amizades, atributos informações individuais. O artigo não diz que todo grafo deve ser usado; pergunta como saber se utilizar suas conexões realmente ajudou.

- **Treino:** exemplos cujos rótulos são usados para ajustar os parâmetros.
- **Validação:** exemplos para escolher configurações, controlar a parada e comparar candidatos.
- **Teste:** só avalia a escolha feita pela validação. Escolher pelo teste é vazamento de informação e invalida a comparação.

## 2. Quatro modelos neurais e um linear

- **Regressão logística (LR):** combina atributos para produzir pontuações de classes. É um modelo de referência simples.
- **MLP (multilayer perceptron):** rede neural que aprende relações não lineares a partir dos atributos sem precisar das arestas. Quando alimentada com atributos já agregados, testa a representação agregada sem uma arquitetura GNN completa.
- **GPR-GNN:** aprende quanto usar de diferentes distâncias de propagação no grafo.
- **SGFormer:** combina um mecanismo de atenção global e uma parte de processamento por grafo. Retirar arestas explícitas não elimina o componente global.
- **c-IGNN:** variante da Inceptive Graph Neural Network, que combina transformações de diferentes hops. Não confundir com outras arquiteturas chamadas IGNN.

Nenhum desses modelos é apresentado como uma criação do artigo. Usamos classes dos códigos dos autores, em uma rotina de ajuste comum e limitada. Isso permite verificar como se comportam sob as mesmas condições, mas não substitui o procedimento completo de ajuste publicado por cada autor.

## 3. As três comparações que explicam tudo

- Raw (F0): pontuação do modelo usando atributos não agregados.
- Observed (Fo): pontuação usando arestas observadas.
- Null (Fn): pontuação média usando grafos randomizados.

B = Fo − F0: ganho líquido comparado a não propagar.

E = Fo − Fn: vantagem das arestas verdadeiras sobre as aleatórias.

L = F0 − Fn: quanto a aleatorização piora em relação aos atributos originais.

A identidade E = B + L é simples, mas é a chave conceitual: se Fo=65%, F0=70%, Fn=50%, então B=−5 pp, E=+15 pp e L=+20 pp. O modelo com as arestas reais bate o aleatório, mas perde contra atributos sem propagação. É errado chamar E positivo de prova de benefício sobre Raw. O exemplo numérico aqui é didático, não resultado experimental.

Usamos dois controles: embaralhar arestas mantendo o grau de cada nó, e gerar um grafo aleatório mantendo a contagem total de arestas. A primeira mantém quantos vizinhos cada nó tem; a segunda não exige isso.

## 4. O mecanismo condicional matemático

A propagação faz média ponderada de informações. Pode reduzir ruído, mas mistura informações de classes distintas. Em um modelo de atributos gaussianos independentes com protótipos conhecidos, derivamos exatamente a probabilidade condicional de acertar a classe. No caso binário, q é quanto peso veio da classe correta e n_eff é a quantidade efetiva de fontes distintas (considerando os pesos repetidos).

A condição q > 1/2 + 1/(2√n_eff explica que a redução de ruído precisa compensar a mistura de sinais.

Construímos dois grafos de oito nós com o mesmo grau, para os quais a precisão esperada no modelo idealizado é:

- Raw: 92,14%.
- Observado: 81,45%.
- Controle construído: 50,00%.

Essas probabilidades dependem do modelo idealizado, não são a macro-F1 de uma GNN treinada. O contraexemplo é construído, não a média de todos os grafos aleatórios. Com 96 grafos gerados na V6, verificamos numericamente a expressão, com discrepância média absoluta de 0,233 ponto percentual. Isso é verificação de cálculo, não prova de uma regra universal para modelos reais.

## 5. O que significa macro-F1?

Precisão: entre os exemplos que o modelo classificou como classe A, quantos realmente são A?

Revocação: entre os exemplos realmente da classe A, quantos o modelo conseguiu identificar?

F1 combina as duas medidas; macro-F1 calcula a média entre as classes, dando o mesmo peso a cada classe. É importante em datasets desbalanceados. Não é a mesma coisa que accuracy, que mede proporção total de acertos.

A diferença de 0,05 numa pontuação entre 0 e 1 são cinco pontos percentuais (pp), não 5% relativos.

## 6. Por que múltiplas sementes foram necessárias?

Redes neurais começam com pesos inicializados aleatoriamente, podem usar dropout e embaralham exemplos durante o treino. Uma semente é um número que fixa o gerador pseudoaleatório e permite repetir uma execução. Cinco sementes ajudam a detectar se um resultado de uma única execução foi sorte.

V7 fixa a primeira partição oficial de cada grafo, roda cinco sementes para cada condição e compara dois conjuntos de hiperparâmetros, restrito e ampliado. Hiperparâmetro é uma decisão que se toma antes de ajustar o modelo, por exemplo, quantidade de neurônios, taxa de aprendizagem e dropout. O conjunto ampliado contém todo o conjunto restrito. Nós escolhemos pela validação, nunca pelo teste. A comparação é pareada: as mesmas sementes, nós e controles. O intervalo t mede a variabilidade condicional ao grafo, à partição e ao conjunto de controles, não a validade para todos os grafos do mundo.

## 7. Como explicar os estágios do artigo

- V5: 10 identidades reais, 288 grafos sintéticos e 696 casos centrais. 147 reversões estritas contra o controle de grau; 34 acima de cinco pp nos dois sentidos. O seletor baseado em controles não deu melhora consistente.
- V6: 96 grafos sintéticos adicionais no mecanismo; oito grafos reais nas partições oficiais (três novos para o estudo); 57 casos reais de modelo/partição, 1.616 ajustes de candidatos.
- V7: extensão de seed e de ajuste na primeira partição de cinco grafos neurais já examinados. Não contar os 85 casos de semente como grafos independentes. O número de ajustes representa configurações treinadas, não experimentos independentes.

## 8. A defesa correta

A principal conclusão: uma topologia observada ser melhor que um controle randomizado não basta para provar melhora sobre atributos puros. Deve-se medir as duas comparações e sua magnitude. Nem todo caso apresenta uma reversão; o efeito varia, e a técnica de seleção testada não provou ganho consistente. Há literatura prévia que já compara controles e baseline de atributos; nossa proposta é investigar as conclusões conflitantes e explicitar o mecanismo e a magnitude, não reivindicar a criação dessa prática.

Antes de assinar, verifique a demonstração, os resultados, os códigos e as referências. Se alguém perguntar "vocês criaram uma GNN nova?", a resposta é **não**. Se perguntar se a conclusão é universal, também é **não**. É uma contribuição metodológica sob condições explícitas.

Não trate o texto escrito por IA como verdade sem validação. Você, os demais autores e, idealmente, um pesquisador externo precisam verificar e conseguir defender o trabalho.

## 9. Resultado final da V7

Todos os 85 casos (17 unidades × 5 sementes), os 2.490 ajustes de candidatos e os 535 registros de condição foram verificados. O B médio de cada unidade é comparado com E para as duas famílias de controles. No conjunto ampliado:

- A reversão estrita nas médias das sementes ocorreu em 2/17 unidades com o controle de grau e 2/17 com o de contagem de arestas.
- A reversão persistiu nas cinco sementes em 0/17 e 0/17 unidades respectivamente; as duas margens passaram de cinco pontos percentuais nas cinco sementes em 0/17 e 0/17.
- Em 136/535 condições, a validação escolheu uma configuração nova na busca ampliada. Os sinais de reversão entre os dois grids coincidiram em 80/85 e 78/85 casos-semente. Mais combinações investigadas não garantem melhor F1 de teste.
- Mantendo a semente original 42 e a grade restrita, 107/107 previsões selecionadas de teste foram idênticas às da V6. Os dois testes de reexecução local de Texas (MLP e c-IGNN) coincidiram dentro da tolerância numérica definida.

A avaliação é mais rigorosa, mas o fenômeno não demonstrou estabilidade forte entre sementes: nenhuma das 17 unidades reverteu nas cinco sementes. Apenas SGFormer em Actor e Texas apresentou reversão nas médias com a grade ampliada, e nenhuma reversão individual dessa grade passou de cinco pp em ambas as margens. Na grade restrita, as unidades eram MLP em Actor e SGFormer em Texas; o número não mudou, mas a composição mudou. Isso enfraquece uma interpretação generalizada e é uma contribuição negativa importante. Somente a primeira partição de cada grafo e dois controles fixos por família foram usados.
