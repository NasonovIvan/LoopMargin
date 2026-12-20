"""Run the paired edit protocol for one local model."""
import json
import time

from backend import network
from memory import cell
from runtime import ROOT, OUT, DEVICE


def answer(tag, config, files, done, save):
    start = time.monotonic()
    spec = json.loads((ROOT/'protocol.json').read_text())
    rows = json.loads((ROOT/'panels.json').read_text())[config['tokenizer_hash']]
    backend = network(tag,config,files,device=DEVICE)
    spec['current_tag']=tag
    cases = []
    for panel in spec['panels']:
        fold='dev' if panel in spec['dev'] else 'test'
        for seed in spec['seeds'][fold]:
            cases.append(cell(backend,rows[panel],spec['models'][tag],seed,spec,panel_id=panel,device=DEVICE))
            print('LLCELL',tag,panel,seed,fold,flush=True)
    save(tag+'_trajectory',dict(tag=tag,depths=spec['models'][tag],test=cases),start)
