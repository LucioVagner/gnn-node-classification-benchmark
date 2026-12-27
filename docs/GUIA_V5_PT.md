# Entenda a V5 do zero

## O problema

Imagine que cada nó seja um artigo, seus atributos sejam palavras que aparecem no texto e suas arestas sejam citações. Machine learning é aprender um padrão usando exemplos rotulados (por exemplo, o tema de alguns artigos), depois prever o tema daqueles que não foram rotulados. Classificação de nós é exatamente essa tarefa em um grafo. Um grafo tem nós e arestas. Uma GNN é uma rede neural que pode combinar atributos dos nós e relações de vizinhança.

A regressão logística transforma atributos em escores de classe e aprende pesos para a classificação. Uma MLP é uma rede neural que aprende transformações não lineares dos atributos. Ambas podem funcionar sem o grafo. Hop2 é aplicar duas vezes um operador de vizinhança normalizado às características, antes de usar o classificador. Isso não é uma arquitetura neural de ponta, mas um filtro controlado de informação. Concat preserva atributos originais e adiciona versões de um/dois saltos.

## O erro que o estudo investiga

Três comparações no mesmo conjunto de treino, validação e teste:
- F0: classificador usando os atributos originais, sem propagação.
- Fo: classificador usando os atributos propagados no grafo original.
- Fn: média de classificadores usando a mesma propagação nos grafos aleatorizados.

B = Fo - F0 é o benefício líquido de usar o filtro. E = Fo - Fn é a vantagem sobre uma conexão aleatorizada. L = F0 - Fn é quanto o controle aleatorizado ficou abaixo da referência sem grafo. E = B + L, uma identidade aritmética. E positivo não garante B positivo.

Exemplo real da V5: no CiteSeer com 20 rótulos de treino e 10 de validação por classe, a propagação de dois saltos perde aproximadamente 2,0 pontos percentuais de macro-F1 frente aos atributos originais e ganha 27,6 pontos frente à média dos grafos de grau preservado. O controle aleatorizado perde 29,6 pontos frente ao modelo sem grafo. A estrutura real é menos ruim que o controle mas, nessa comparação, não é a melhor escolha.

## O que são os controles?

Grau é o número de conexões de um nó. Trocar extremos de duas arestas sem alterar o grau é uma forma de perturbar a rede mantendo uma característica importante. O segundo controle amostra pares de nós uniformemente mantendo só a quantidade de arestas. Nenhum deles é a verdade absoluta; a escolha muda a interpretação.

NTV mede quanto o filtro altera os atributos; NSV compara distâncias entre pares conectados e não conectados. Se os atributos dos vizinhos já são similares, NSV tende a ser menor que 0,5. A NSV dos rótulos, sob poucos rótulos, pode estar indefinida porque quase não existem pares rotulados conectados. Comparamos as medidas tradicionais com os resultados de validação, incluindo o quanto o controle aleatório ajuda (ou não) a escolher um modelo.

## Rigor e resultados

Treino ajusta o modelo, validação escolhe hiperparâmetros e teste mede o desempenho final. O protocolo admite uso dos atributos e conexões de todos os nós (transdutivo), mas não dos rótulos de teste. Macro-F1 dá peso igual a cada classe, ao contrário de uma simples taxa total de acertos. Sementes fixam escolhas pseudorrandômicas. Os 696 cenários não são 696 grafos independentes: alguns compartilham o mesmo grafo e conjunto de teste.

V5: 10 benchmarks (dois novos), 288 novos grafos sintéticos; 696 casos, 14.880 ajustes de candidatos de regressão logística. Houve 147 inversões de sinal: benefício negativo em relação a atributos, mas vantagem positiva em relação ao controle de grau. 34 casos mantêm ambos os contrastes acima de cinco pontos em magnitude. O controle alternativo muda o sinal do contraste em 80 casos. A regra binária de seleção Gate75 perde 0,83 ponto em média nos benchmarks em relação a usar somente validação. Os novos comparadores demonstram que acrescentar evidência do controle nulo não produz ganho consistente. Cientificamente isso é informativo: randomizar é um diagnóstico, não uma justificativa automática para usar a rede.

## Como defender o trabalho

- Não diga que inventamos a regressão logística, GNNs, randomização ou as medidas de Luan.
- A contribuição é a avaliação comparativa e prospectiva das interpretações do controle, e a avaliação de seu valor incremental sob escassez de rótulos.
- Não diga que as arquiteturas oficiais foram reproduzidas nos resultados de seus artigos. Rodamos suas classes de modelo com máscaras e treinamento padronizados do nosso experimento.
- Não conte 14.880 treinamentos como casos independentes; são ajustes de dois valores de regularização em representações/controles diferentes.
- Reconheça o resultado negativo da seleção: não vendemos Gate75 como superior.
- Leia o artigo, reproduza os scripts, explique os resultados a um orientador/coautor e confirme autoria, afiliação e direitos antes do envio.
