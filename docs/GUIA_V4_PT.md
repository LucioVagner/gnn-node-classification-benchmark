# Guia da V4 — do zero

Machine learning é um método de ajustar um modelo usando exemplos: no nosso caso, exemplos são nós de um grafo, com informações (características) e uma classe a prever. Um grafo tem nós e arestas (conexões). Uma GNN (Graph Neural Network) usa também informações de vizinhos; uma MLP convencional usa apenas as características do próprio nó, neste estudo.

Imagine artigos científicos: o nó é um artigo, suas características podem representar palavras, e arestas representam citações. A classe é a área temática. Se os vizinhos ajudam, a informação deles melhora o classificador. Se atrapalham, misturar tudo pode apagar as diferenças. Chamamos essa mistura de propagação. Hop1 usa um passo, Hop2 usa dois e Concat preserva também os dados originais.

O estudo faz duas perguntas separadas:
1. Original menos Raw (B): usar a propagação foi melhor do que só usar as características do nó?
2. Original menos null (E): as conexões verdadeiras foram melhores do que conexões aleatoriamente trocadas, mantendo exatamente a quantidade de vizinhos de cada nó?

Um modelo pode ir muito mal em conexões aleatórias (por exemplo F1 20) e melhor nas verdadeiras (F1 45), mas ainda perder para as características originais (F1 50). Logo E=25 pp e B=-5 pp. Isso não significa "o grafo é inútil", e sim "este filtro específico não compensou".

Treino ajusta o modelo; validação escolhe configurações; teste avalia o vencedor sem influenciar a escolha. Usamos 5 ou 20 rótulos de treino por classe e 5 ou 10 de validação. Os exemplos não rotulados fornecem características e estrutura, não respostas. Macro-F1 tira a média da qualidade de classificação de cada classe, inclusive classes pequenas.

Gate75: se uma representação com vizinhos não superar os dados originais e o percentil 75 das conexões reconectadas na validação, ela não é elegível. Entre as elegíveis, escolhemos a maior qualidade de validação. Comparação simples ignora a reconexão e seleciona a melhor representação na validação. No experimento de 256 casos, o gate teve ganho médio de apenas 0,13 pp e mudou a decisão em 21 casos, ganhando 11 e perdendo 10. Não é solução milagrosa. Os controles são úteis para explicar o comportamento das arquiteturas, mas não provaram que devemos sempre usá-los para decidir.

A pesquisa anterior observava um c-IGNN que quase sempre previa uma classe. A V4 mudou as divisões e o treinamento, tendo 6 configurações e dois seeds, e incluiu uma variante de identidade (mesmo modelo com características sem vizinhos). A recuperação não permite atribuir a diferença exclusivamente a uma única alteração, mas confirma que o antigo número não era base para condenar a arquitetura.

Distinguir comparação, hipótese e conclusão é essencial na defesa: este artigo não inventa GNNs, não prova superioridade universal e não garante publicação. Ele testa um diagnóstico, encontra condições nas quais os contrastes discordam e mede honestamente o limitado valor adicional de uma regra de decisão.
