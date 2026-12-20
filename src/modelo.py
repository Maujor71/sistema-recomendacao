"""Sistema de recomendação — estudo com dados simulados rotulados.
Verdade conhecida: preferências latentes por segmento plantado.
Baselines: popularidade; filtragem colaborativa item-item (cosseno).
Métricas de ranking: Precision@K, Recall@K, NDCG@K. Divisão temporal.
"""
import numpy as np

def gerar(seed=42, n_users=2000, n_items=300, n_seg=5):
    rng=np.random.default_rng(seed)
    seg=rng.integers(0,n_seg,n_users)
    item_seg=rng.integers(0,n_seg,n_items)
    pop=rng.zipf(1.3,n_items).astype(float); pop/=pop.sum()
    inter=[]
    for u in range(n_users):
        pref=np.where(item_seg==seg[u],3.0,0.4)*pop
        pref/=pref.sum()
        k=rng.integers(8,25)
        items=rng.choice(n_items,size=k,replace=False,p=pref)
        for t,i in enumerate(items): inter.append((u,int(i),t))
    return inter,seg,item_seg

def split_temporal(inter,frac=0.2):
    treino,test={},{}
    from collections import defaultdict
    por=defaultdict(list)
    for u,i,t in inter: por[u].append((t,i))
    for u,l in por.items():
        l.sort(); corte=max(1,int(len(l)*(1-frac)))
        treino[u]=[i for _,i in l[:corte]]; test[u]=[i for _,i in l[corte:]]
    return treino,test

def metricas(rec,test,k=10):
    P=R=N=0; n=0
    for u,verd in test.items():
        if not verd: continue
        top=rec.get(u,[])[:k]; hits=[1 if i in verd else 0 for i in top]
        P+=sum(hits)/k; R+=sum(hits)/len(verd)
        dcg=sum(h/np.log2(j+2) for j,h in enumerate(hits))
        idcg=sum(1/np.log2(j+2) for j in range(min(k,len(verd))))
        N+=dcg/idcg if idcg else 0; n+=1
    return {"precision@10":round(P/n,4),"recall@10":round(R/n,4),"ndcg@10":round(N/n,4)}

def recomendar_popularidade(treino,n_items=300,k=10):
    from collections import Counter
    c=Counter(i for v in treino.values() for i in v)
    ordem=[i for i,_ in c.most_common()]
    return {u:[i for i in ordem if i not in set(v)][:k] for u,v in treino.items()}

def recomendar_item_item(treino,n_items=300,k=10):
    M=np.zeros((len(treino),n_items))
    users=sorted(treino)
    for r,u in enumerate(users): M[r,treino[u]]=1
    norma=np.linalg.norm(M,axis=0); norma[norma==0]=1
    S=(M.T@M)/np.outer(norma,norma); np.fill_diagonal(S,0)
    rec={}
    for r,u in enumerate(users):
        score=M[r]@S; score[treino[u]]=-1
        rec[u]=list(np.argsort(-score)[:k])
    return rec

if __name__=="__main__":
    inter,seg,iseg=gerar(); treino,test=split_temporal(inter)
    print("popularidade",metricas(recomendar_popularidade(treino),test))
    print("item-item   ",metricas(recomendar_item_item(treino),test))
