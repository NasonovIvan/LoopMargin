"""Reproduce the main short-answer write for Ouro-1.4B, panel A, start 6301031."""
import argparse, csv, hashlib, json
from pathlib import Path

def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def inputs(tokenizer, passages, cfg):
    from tokenizers import Tokenizer
    assert sha(tokenizer)==cfg['tokenizer_hash'], 'Wrong tokenizer'
    tok=Tokenizer.from_file(str(tokenizer))
    lines=passages.read_text().splitlines()
    panel=cfg['panel']
    for group in ('anchors','utility'):
        panel[group]=[]
    with open('language.csv') as f:
        for row in csv.DictReader(f):
            if (row['study'],row['panel'])!=('main','A'): continue
            text=' '.join(json.loads(lines[int(row['line0'])])['text'].split()[-32:])
            assert hashlib.sha256(text.encode()).hexdigest()==row['sha256']
            p=tok.encode(text.rsplit(' ',1)[0],add_special_tokens=False).ids
            seq=tok.encode(text,add_special_tokens=False).ids
            assert p==seq[:len(p)]
            panel[row['role']].append(dict(id=row['sha256'],x=p,target_ids=seq[len(p):]))
    assert [len(panel[k]) for k in ('anchors','utility')]==[8,64]
    assert hashlib.sha256(json.dumps([[r['x'],r['target_ids']] for k in ('anchors','utility') for r in panel[k]]).encode()).hexdigest()==cfg['tokens_hash']
    return panel

def run(weights,panel,cfg):
    import torch
    from model import Model,load
    from memory import cell
    assert [sha(weights)]==cfg['weight_sha256'], 'Wrong checkpoint'
    net=Model('ouro',load([weights],'cuda'))
    def forward(prepared,rows,pos,levels,params):
        return torch.stack([x[rows,pos] for i,x in enumerate(net.steps(prepared,params,max(levels)),1) if i in levels],1)
    def output(values):
        return torch.nn.functional.linear(values.to(net.head.dtype),net.head).float()
    backend=((net.width,net.width),net.prepare,forward,output)
    return cell(backend,panel,cfg['depths'],6301031,cfg['spec'],panel_id='A')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tokenizer',type=Path)
    parser.add_argument('passages',type=Path)
    parser.add_argument('--weights',type=Path)
    args=parser.parse_args()
    cfg=json.loads(Path('one_write.json').read_text())
    panel=inputs(args.tokenizer,args.passages,cfg)
    if args.weights:
        print(json.dumps(run(args.weights,panel,cfg)))
    else:
        print('Input check passed. No training requested.')
