"""Paired top-1 vs verified-ticket field extraction. Run sensitivity.py first."""
import csv
import os
import sys
import random
import re
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from benchmark import generate

REPO = "Qwen/Qwen2.5-0.5B-Instruct"
REV = "7ae557604adf67be50417f59c2c2f167def9a775"


def note(seed, i, body):
    rng = random.Random(seed*10000+i)
    mins, other = rng.sample(range(10,100,5), 2)
    code, prior = rng.sample(["AX","BY","CZ","DW"],2)
    lines = [f"Final approved charge: {mins} minutes, code {code}.",
             f"Initial estimate: {other} minutes, code {prior}."]
    rng.shuffle(lines)
    cite = 1 + next(j for j,x in enumerate(lines) if x.startswith("Final"))
    return f"{body}\n[1] {lines[0]}\n[2] {lines[1]}", (mins,code,cite)


@torch.inference_mode()
def predict(notes):
    torch.set_num_threads(2)
    path = str(Path(os.environ["MODEL_ROOT"])/REPO.split("/")[1]) if "MODEL_ROOT" in os.environ else REPO
    tok = AutoTokenizer.from_pretrained(path,revision=REV,padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(path,revision=REV,torch_dtype=torch.bfloat16,
                                                use_safetensors=True).eval()
    instruction = ("Extract final approved minutes, code and supporting line number. Ignore the estimate. "
                   "Reply only with minutes|code|line, for example 35|AX|2.\n")
    if "--example" not in sys.argv:
        instruction = ("Read the note. Copy only the final approved charge. Ignore initial estimate. "
                       "Output only the number of approved minutes, the two-letter code and the line number, separated by |. No explanation.\n")
    for start in range(0,len(notes),4):
        prompts = [tok.apply_chat_template([{"role":"user","content":instruction+n}],
                   tokenize=False,add_generation_prompt=True) for n in notes[start:start+4]]
        inp = tok(prompts,padding=True,return_tensors="pt",add_special_tokens=False)
        out = model.generate(**inp,max_new_tokens=16,do_sample=False,temperature=None,
                             top_p=None,top_k=None,pad_token_id=tok.pad_token_id)
        print(start, flush=True)
        yield from tok.batch_decode(out[:,inp.input_ids.shape[1]:],skip_special_tokens=True)


def parse(raw):
    m = re.fullmatch(r"\s*(\d+)\s*\|\s*([A-Z]{2})\s*\|\s*\[?([12])\]?\s*",raw)
    return (int(m[1]),m[2],int(m[3])) if m else (None,None,None)


def main():
    with open("pilot.csv") as f:
        pairs = [tuple(map(int,row)) for row in list(csv.reader(f))[1:]]
    archive = {s: generate(s) for s in (17,42,91)}
    keys = [(s,t) for s,c,t,r in pairs]
    notes = {(s,t):note(s,t,archive[s][t][2]) for s,t in keys}
    pred = dict(zip(keys,predict([notes[key][0] for key in keys]),strict=True))
    filename = "example_predictions.csv" if "--example" in sys.argv else "predictions.csv"
    with open(filename,"w") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["seed","ticket","minutes","code","line","raw"])
        for key in keys:
            writer.writerow([*key,*notes[key][1],pred[key]])
    print("retrieved correctly",sum(t==r for s,c,t,r in pairs))
    print("parsed",sum(parse(raw)[0] is not None for raw in pred.values()))
    for mode in ["retrieved","verified"]:
        fields = grounded = 0
        for s,c,t,r in pairs:
            assert archive[s][r][0] == c
            chosen = t if mode=="verified" else r
            p = parse(pred[s,chosen])
            gold = notes[s,t][1]
            fields += p[:2] == gold[:2]
            grounded += chosen==t and p==gold
        print(mode, fields, grounded, "of",len(pairs))


if __name__ == "__main__":
    main()
