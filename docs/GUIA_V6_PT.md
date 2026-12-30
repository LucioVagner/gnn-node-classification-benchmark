# Guia V6 — entenda o artigo do zero

## O problema

Imagine que cada pessoa de uma rede tenha atributos (idade, interesses, etc.) e conexões (amizades). Queremos prever uma categoria de cada pessoa. Em aprendizado supervisionado, o modelo aprende a relação entre exemplos com rótulo conhecido e seus atributos; depois prevê rótulos que não foram revelados durante o treino. A regressão logística (LR) transforma os atributos em pontuações para classes; uma MLP pode aprender relações não lineares. Uma GNN (rede neural de grafos) também usa as conexões para combinar informações entre nós.

Um grafo tem nós (pessoas, artigos, páginas) e arestas (ligações). Uma etiqueta ou rótulo é a classe a prever. Homofilia é a tendência de nós da mesma classe estarem conectados. Heterofilia descreve a mistura de classes diferentes. Nenhuma delas, sozinha, determina se a propagação ajuda.

## O que o artigo pergunta

Se um modelo funciona melhor com as arestas verdadeiras do que com arestas aleatórias, isso prova que usar arestas é melhor que usar apenas atributos? Não. São duas comparações.

- **Raw**: só atributos; pontuação F0.
- **Hop2**: agrega informação de até dois passos, pelas arestas observadas; pontuação Fo.
- **Null**: mesma agregação em um grafo randomizado; pontuação Fn, média de vários controles.
- **Concat**: mantém os atributos originais e adiciona suas versões agregadas.

B = Fo − F0 mede o ganho líquido. E = Fo − Fn mede vantagem sobre o controle. L = F0 − Fn é a perda do controle em relação ao raw. E = B + L. É possível E positivo e B negativo. Isso quer dizer que a aleatorização piorou a previsão mais do que a topologia observada — não que usar a topologia tenha sido melhor que não usar nenhuma.

## O avanço matemático de V6

O experimento condicional é um modelo simplificado, com etiquetas conhecidas na geração dos dados. Atributos contêm um sinal correspondente à classe e ruído gaussiano independente. Uma matriz W combina os atributos. O filtro pode reduzir ruído, mas também misturar sinais de classes diferentes. Para duas classes, a equação derivada dá exatamente a probabilidade de a classe verdadeira vencer, sob essas hipóteses. O termo q mede quanto peso a agregação mantém na classe correta; n_eff mede quantas fontes efetivamente independentes contribuem, contando corretamente os pesos repetidos de caminhos.

O limiar q > 1/2 + 1/(2√n_eff) significa que a redução de ruído só compensa a mistura de classes quando há retenção suficiente do sinal. Dois grafos simples com oito nós, ambos com grau três, fornecem um contraexemplo explícito. Para delta=2: raw 92,14%, observado 81,45%, controle construído 50%. São probabilidades de acerto do modelo idealizado, não a métrica de uma GNN treinada. O controle é uma alternativa construída, não a média das aleatorizações.

O cálculo foi confrontado com 64 sorteios de ruído por condição em 96 grafos novos. A diferença absoluta média foi 0,233 ponto percentual; 22/96 grafos têm reversão estrita contra o controle de grau e 21/96 contra o controle de contagem de arestas. Nenhuma delas excede cinco pontos nos dois sentidos. Esses números confirmam a implementação da expressão, não uma lei universal.

## Como os experimentos aprendem

1. Separe treino, validação e teste de acordo com a regra publicada no protocolo.
2. Ajuste o modelo usando os rótulos de treino.
3. Escolha a configuração pela validação, nunca pelo teste.
4. Meça o desempenho da configuração escolhida no teste.
5. Repita as condições usando exatamente os mesmos nós em cada grupo.
6. Compare B, E e L; não escolha apenas os casos que favorecem a hipótese.

Macro-F1 é a média dos F1 de todas as classes. F1 combina precisão (quantas previsões estão corretas) e revocação (quantos exemplos verdadeiros foram encontrados). É útil quando classes têm tamanhos diferentes. Ponto percentual não é porcentagem relativa: de 60% para 55% são −5 pp.

Na V5: 10 grafos reais, 288 grafos gerados e 696 casos centrais; 147 reversões estritas contra o controle de grau, 34 com ambos os contrastes acima de cinco pp. A tentativa de usar evidência de controles para selecionar representações não melhorou de forma consistente a validação ordinária.

## Por que comparar arquiteturas?

GPR-GNN aprende a combinar diferentes distâncias de propagação; SGFormer tem uma parte global que não depende das arestas explícitas; c-IGNN tem uma formulação implícita de propagação. Foram usadas classes de implementação dos seus autores, com versões fixadas e um procedimento de treinamento comum. O teste sem arestas é uma ablação de cada arquitetura; não é necessariamente idêntico a uma MLP. As comparações não reproduzem a busca de hiperparâmetros publicada originalmente, portanto não são um ranking de estado da arte.

## O que defender em uma apresentação

O resultado não é “GNNs são ruins” ou “grafos aleatórios são inúteis”. É mais preciso: bater um controle randomizado é evidência de que a topologia observada é melhor que aquele controle; não é evidência suficiente de que a propagação melhora sobre atributos. A comparação deve incluir as duas referências, a magnitude e o contexto. Uma evidência teórica sob hipóteses explícitas reforça a interpretação.

Leia a seção de limitações: partições repetidas se sobrepõem, o ajuste é limitado, as duas aleatorizações alteram outras propriedades além das monitoradas, e os dados não representam toda aplicação possível. O estudo é reproduzível no sentido de registrar as entradas, máscaras, decisões e resultados, mas a reprodução integral por pesquisadores externos ainda é necessária.

## Números finais V6 nas partições publicadas

13 identidades de grafos reais no total acumulado do artigo, sendo oito na extensão V6. Foram 18 casos de LR, 11 de MLP e 28 casos de arquitetura original (GPR-GNN, SGFormer e c-IGNN). Isso produziu 1.616 ajustes de candidatos, preservados em 25 arquivos de resultados por grafo/modelo. Foram cinco reversões estritas nos 18 casos de LR (cada família de controle), três nos 11 de MLP (cada família), e quatro nos 28 casos de arquitetura original contra o controle de grau (seis contra contagem de arestas). O fenômeno existe, não é universal. Os modelos não são necessariamente ajustados com a melhor receita publicada de cada arquitetura. Nenhum aviso de convergência de LR foi registrado. Os 32 testes automatizados foram aprovados.
