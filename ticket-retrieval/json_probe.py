"""Paired JSON decoding on two verified tickets per customer."""
import sys
import csv
import json
import os
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from billing import REPO, REV, note
from benchmark import generate

PROMPT = ('Return only a compact JSON object with keys "minutes", "code", "line" in that order. '
          'Extract the final approved minutes (integer), service code (string) and supporting '
          'line number (integer). Ignore the initial estimate.\n')


def check(raw, gold):
    try:
        obj = json.loads(raw)
    except ValueError:
        return 0, 0, 0
    if (type(obj) is not dict or set(obj) != {"minutes","code","line"}
            or type(obj["minutes"]) is not int or type(obj["code"]) is not str
            or type(obj["line"]) is not int):
        return 0, 0, 0
    values = (obj["minutes"],obj["code"],obj["line"])
    return 1, int(values[:2]==gold[:2]), int(values==gold)


def grammar(tok):
    tree = {}
    for minutes in range(10,100,5):
        for code in ("AX","BY","CZ","DW"):
            for line in (1,2):
                text = json.dumps(dict(minutes=minutes,code=code,line=line),separators=(",",":"))
                ids = tok.encode(text,add_special_tokens=False)
                assert len(ids)<24
                node = tree
                for token in ids:
                    node = node.setdefault(token,{})
                node[tok.eos_token_id] = {}
    return tree


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    path = str(Path(os.environ["MODEL_ROOT"])/REPO.split("/")[1]) if "MODEL_ROOT" in os.environ else REPO
    tok = AutoTokenizer.from_pretrained(path,revision=REV,padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(path,revision=REV,torch_dtype=torch.bfloat16,
                                                use_safetensors=True).eval()
    tree = grammar(tok)
    with open("pilot.csv") as f:
        cases = [tuple(map(int,r)) for i,r in enumerate(list(csv.reader(f))[1:]) if i%18<2]
    assert len(cases)==24 and len(set((s,c) for s,c,t,r in cases))==12
    archive = {s:generate(s) for s in (17,42,91)}
    extended = "--extended" in sys.argv
    with open("json_extended.csv" if extended else "json_results.csv","w") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["seed","customer","ticket","mode","schema","fields","grounded","raw"])
        for i in range(0,24,4):
            chunk = cases[i:i+4]
            data = [note(s,t,archive[s][t][2]) for s,c,t,r in chunk]
            prompts = [tok.apply_chat_template([{"role":"user","content":PROMPT+n}],
                       tokenize=False,add_generation_prompt=True) for n,g in data]
            inp = tok(prompts,padding=True,return_tensors="pt",add_special_tokens=False)
            width = inp.input_ids.shape[1]

            def allowed(batch, seq):
                node = tree
                for token in seq[width:].tolist():
                    if token in (tok.eos_token_id,tok.pad_token_id):
                        return [tok.eos_token_id]
                    node = node[token]
                return list(node)

            for mode in (("free",) if extended else ("free","constrained")):
                out = model.generate(**inp,max_new_tokens=64 if extended else 24,do_sample=False,temperature=None,
                                     top_p=None,top_k=None,pad_token_id=tok.pad_token_id,
                                     prefix_allowed_tokens_fn=allowed if mode=="constrained" else None)
                for (s,c,t,r),(_,gold),raw in zip(chunk,data,tok.batch_decode(out[:,width:],skip_special_tokens=True)):
                    writer.writerow([s,c,t,mode,*check(raw,gold),raw])
                f.flush()
                print(i,mode,flush=True)


if __name__=="__main__":
    main()
