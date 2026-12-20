import sys; sys.path.insert(0,"src")
from modelo import gerar,split_temporal,metricas,recomendar_popularidade,recomendar_item_item
def test_pipeline():
    inter,_,_=gerar(n_users=200); tr,te=split_temporal(inter)
    for rec in (recomendar_popularidade(tr),recomendar_item_item(tr)):
        m=metricas(rec,te); assert all(0<=v<=1 for v in m.values())
