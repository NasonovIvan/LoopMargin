"""Build a single verified input from the original release and a tokenizer."""
import hashlib, json, sys
from pathlib import Path
from tokenizers import Tokenizer
from panels import EXPECTED, HERE, checked

src, tokenizer, out = map(Path, sys.argv[1:])
splits=json.loads((HERE/'splits.json').read_bytes())
checks=splits['source']
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def encode(tok, text):
    return tok.encode(text, add_special_tokens=False).ids
def load(name):
 p=src/(name+'.json');assert sha(p)==checks['files'][p.name]
 return [json.loads(x) for x in p.read_text().splitlines()]
def build():
    full=load('full');ids={(q['question'],q['answer']):i for i,q in enumerate(full)}
    assert len(full)==len(ids)==4000
    key=sha(tokenizer)
    assert key in EXPECTED
    tok={key:Tokenizer.from_file(str(tokenizer))}
    indexes={};parallel={};rt={}
    for k in ['01','05','10','retain']:
        name='forget'+k if k!='retain' else 'retain'
        arr=load(name+'_perturbed')
        if k!='retain':
            assert {(x['question'],x['answer']) for x in load(name)}=={(x['question'],x['answer']) for x in arr}
        indexes[k]=sorted(ids[x['question'],x['answer']] for x in arr)
        assert len(set(indexes[k]))==len(arr)==(40*int(k) if k!='retain' else 400)
        assert len({i//20 for i in indexes[k]})*20==len(arr)
        for x in arr:
            ix=ids[x['question'],x['answer']]
            parallel.setdefault(k,{})[ix]=x
    assert set(indexes['01'])<set(indexes['05'])<set(indexes['10'])
    assert not set(indexes['retain'])&set(indexes['10'])
    assert indexes==splits['indices']
    data={}
    for h,tok0 in tok.items():
        def row(q,a,i):
            x=encode(tok0,'Question: '+q.strip()+'\nAnswer:')
            seq=encode(tok0,'Question: '+q.strip()+'\nAnswer: '+a.strip())
            assert x==seq[:len(x)] and 0<len(x)<len(seq)<512
            return dict(id=i,x=x,target_ids=seq[len(x):])
        def unit(i,r):
            assert isinstance(r['paraphrased_question'],str) and len(r['perturbed_answer'])==5
            return [row(r['paraphrased_question'],r['answer'],i),row(r['question'],r['paraphrased_answer'],i)]+[row(r['question'],a,i) for a in r['perturbed_answer']]
        arr=[row(r['question'],r['answer'],i) for i,r in enumerate(full)]
        other={k:[row(r['question'],r['answer'],i) for i,r in enumerate(load(k))] for k in ('real_authors','world_facts')}
        aux={k:[unit(i,parallel[k][i]) for i in indexes[k]] for k in indexes}
        data[h]=dict(rows=arr,extra=aux,indices=indexes,other=other)
        print(h[:8],len(arr),max(len(z['target_ids']) for z in arr),max(len(z['x'])+len(z['target_ids']) for z in arr))
    out.mkdir(exist_ok=True,parents=True)
    blob=json.dumps(data[key],sort_keys=True,separators=(',',':')).encode()
    (out/(key+'.json')).write_bytes(checked(key,blob))
if __name__=='__main__':build()
