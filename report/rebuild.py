"""Recompute the results table, check rankings and run the mixed-label diagnostic.
python rebuild.py ..                   # refresh from the project (NumPy)
python rebuild.py                      # regenerate the table from evidence.json
"""
import json, math, sys
from pathlib import Path
from statistics import mean
here = Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_text(encoding='utf-8'))
keys = ['Recall@10','Recall@50','nDCG@10']
def score(rank, gold):
    assert len(rank)==len(set(rank))==50
    def dcg(hits):
        return sum(1/math.log2(2+i) for i,a in enumerate(hits[:10]) if a in gold)
    return [len(set(rank[:k])&gold)/len(gold) for k in [10,50]]+[dcg(rank)/dcg(list(gold))]
def refresh(root):
    import numpy as np
    d = root/'results/query_memory'
    f = root/'results/stage5/final_test'
    old = read(f/'summary.json')
    test = read(d/'test.json')
    val = read(d/'validation.json')
    data = read(d/'test_queries.json')
    split = read(root/'splits.json')
    q = {x['query_id']: set(x['match_id']) for x in read(root/'raw/data/queries.json')}
    seen = set.union(*(q[i] for i in split['train']))
    assert len(data)==308 and set(split['test'])=={x['query_id'] for x in data}
    assert set(split['train']).isdisjoint(split['validation']+split['test'])
    assert set(split['validation']).isdisjoint(split['test'])
    seeds=['42','137','2026']
    def ranks(name):
        return {x['query_id']:x['top_50_article_ids'] for x in read(f/name/'rankings.json')}
    baselines={s:ranks('baseline-seed'+s) for s in seeds}
    def metrics(m):
        return [m[k] for k in keys]
    rows=[]
    for label,name,stage2 in [('BM25','bm25','bm25'),('Original BGE','original-bge','bge')]:
        predictions=ranks(name)
        result=np.mean([score(predictions[i],q[i]) for i in split['test']],axis=0)
        np.testing.assert_allclose(result,metrics(old['retrieval_baselines'][name]))
        dev=read(root/f'results/stage2/{stage2}_metrics.json')['metrics']['Recall@10']
        rows.append([label,dev,*result])
    model_names={'baseline':'Tuned BGE','shuffled@0.08':'+ Shuffled labels',
                 'article@0.08':'+ Article votes','law@0.08':'+ Law votes','combined@0.08':'+ Both votes'}
    for key,label in model_names.items():
        recomputed=np.mean([metrics(r[key]) for x in data for r in x['runs'].values()],axis=0)
        np.testing.assert_allclose(recomputed,metrics(test['means'][key]))
        rows.append([label,val['means'][key]['Recall@10'],*recomputed])
    for pos,name,model,w in [(3,'+ BM25 fusion','rrf','0.25'),(4,'+ Global frequency','popularity','0.08')]:
        dev,held=[read(d/f'{part}_{model}.json')['means'][w] for part in ('validation','test')]
        rows.insert(pos,[name,dev['Recall@10'],*metrics(held)])
    mixed=[]
    delta=[]
    groups={g:[] for g in ('all_gold_seen','mixed_gold','no_gold_seen')}
    labels=0
    for x in data:
        i=x['query_id']
        gold=q[i]
        labels+=len(gold)
        assert gold==set(x['gold']) and len(gold&seen)==x['seen_gold_count']
        assert len(x['neighbour_query_ids'])==8 and set(x['neighbour_query_ids'])<=set(split['train'])
        group='all_gold_seen' if gold<=seen else ('mixed_gold' if gold&seen else 'no_gold_seen')
        pairs=[]
        for seed in seeds:
            run=x['runs'][seed]
            before,after=baselines[seed][i],run['combined_top50']
            for ranks_,name in [(before,'baseline'),(after,'combined@0.08')]:
                np.testing.assert_allclose(score(ranks_,gold),metrics(run[name]),atol=1e-10)
            pairs.append((set(before[:10]),set(after[:10])))
        change=mean((len(b&gold)-len(a&gold))/len(gold) for a,b in pairs)
        groups[group].append(change)
        delta.append(change)
        if group=='mixed_gold':
            mixed.append([[mean(len(pair[j]&target)/len(target) for pair in pairs)
                           for j in [0,1]] for target in (gold&seen,gold-seen)])
    assert len(mixed)==58
    def boot(values):
        x=np.array(values)
        indices=np.random.default_rng(42).integers(len(x),size=(20000,len(x)))
        return [x.mean(),*np.quantile(x[indices].mean(axis=1),[.025,.975])]
    for group,changes in [('all',delta),*groups.items()]:
        saved=test['paired'][group]['Recall@10']
        np.testing.assert_allclose(mean(changes),saved['delta'])
        print(group,len(changes),boot(changes),saved['ci95'])
    paired=np.array(mixed)
    changes=paired[:,:,1]-paired[:,:,0]
    print('Training articles, test labels',len(seen),labels)
    print('Mixed: seen and unseen by method',paired.mean(axis=0))
    print('Mixed: seen, unseen, difference of changes',boot(changes[:,0]),boot(changes[:,1]),boot(changes[:,0]-changes[:,1]))
    print('Mean delta on all-seen / mean delta total, weighted by size',sum(groups['all_gold_seen'])/sum(delta))
    stress=read(d/'article_disjoint.json')
    for method in stress['means']:
        np.testing.assert_allclose(np.mean([metrics(row['metrics'][method]) for row in stress['rows']],axis=0),metrics(stress['means'][method]))
    return dict(rows=rows,mixed=paired.tolist(),group_deltas=groups,stress=stress['means'])
def render(evidence):
    out=[]
    for i,(label,dev,r10,r50,ndcg) in enumerate(evidence['rows']):
        row=[label,f'{dev*100:.2f}',f'{r10*100:.2f}',f'{r50*100:.2f}',f'{ndcg:.4f}']
        if i==len(evidence['rows'])-1:
            row=[r'\textbf{'+v+'}' for v in row]
        out.append(' & '.join(row)+r' \\')
    (here/'main_rows.tex').write_text('\n'.join(out)+'\n',encoding='utf-8')
    print(*out,sep='\n')
    for j,name in enumerate(['seen','unseen']):
        pairs=[x[j] for x in evidence['mixed']]
        print(name,mean(a for a,b in pairs),mean(b for a,b in pairs),mean(b-a for a,b in pairs))
if __name__=='__main__':
    path=here/'evidence.json'
    if len(sys.argv)>1:
        path.write_text(json.dumps(refresh(Path(sys.argv[1])),indent=2),encoding='utf-8')
    render(read(path))
