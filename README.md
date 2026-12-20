# Sistema de Recomendação — estudo com dados simulados

![CI](https://github.com/Maujor71/sistema-recomendacao/actions/workflows/ci.yml/badge.svg)

Estudo autoral de recomendação com **dados simulados rotulados** e verdade conhecida
(preferências latentes por segmento plantado). Fundamento: Wang, Pu & Wang,
*Deep Learning Recommender Systems* (Cambridge, 2025) e Falk, *Practical
Recommender Systems* (Manning, 2018) — os livros fundamentam, o código e o
estudo são próprios.

## Método
- 2.000 usuários, 300 itens, 5 segmentos plantados; popularidade enviesada.
- Divisão temporal por usuário (últimos 20% como teste), sem vazamento.
- Baselines: popularidade e filtragem colaborativa item-item (cosseno).
- Métricas de ranking: Precision@10, Recall@10, NDCG@10.

## Resultados (seed 42)
| Modelo | Precision@10 | Recall@10 | NDCG@10 |
|---|---|---|---|
| Popularidade | 0,2573 | 0,7439 | 0,6535 |
| Item-item | 0,2599 | 0,7502 | 0,6586 |

Leitura honesta: nesta simulação a popularidade já captura quase tudo, porque o
viés de popularidade é forte; a filtragem colaborativa ganha pouco. É o
resultado correto do desenho, não defeito escondido: recomendação só paga
quando a preferência individual supera o sinal global.

## Limites
Dados simulados não provam desempenho em produção. Avaliação offline não mede
efeito causal da recomendação; isso exigiria experimento online com holdout.
Cold start, viés de exposição e bolha de filtro são discutidos como riscos de
governança, não resolvidos aqui.

## Como rodar
`python3 src/modelo.py`

## Licença

Código e texto: licença MIT (ver `LICENSE`). Dado simulado neste repositório, gerado por `src/modelo.py`.

