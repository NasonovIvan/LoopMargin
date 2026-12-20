"""Development protocol, separate from the main cohort."""
import json
import time

from backend import network
from memory import cell, validation_choice
from runtime import ROOT, DEVICE


def answer(tag, config, files, done, save):
    start = time.monotonic()
    spec = json.loads((ROOT/'protocol.json').read_text())
    rows = json.loads((ROOT/'panels.json').read_text())[config['tokenizer_hash']]
    backend = network(tag,config,files,device=DEVICE)
    v = [cell(backend,rows['validation'],spec['models'][tag],seed,spec,device=DEVICE)
         for seed in spec['seeds']['validation']]
    choices = {method:validation_choice([x['arms'][method] for x in v],spec['lrs'],spec['checkpoints'])
               for method in spec['arms']}
    t = []
    for seed in spec['seeds']['test']:
        t.append(cell(backend,rows['test'],spec['models'][tag],seed,spec,choices,device=DEVICE))
        print('LLCELL',tag,seed,'test',flush=True)
    save(tag+'_trajectory',dict(tag=tag,depths=spec['models'][tag],validation=v,test=t,choices=choices),start)
