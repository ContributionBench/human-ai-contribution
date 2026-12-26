"""Fresh deterministic, fictional and executable decision tasks. No API dependency."""
from itertools import product
from pathlib import Path
import hashlib, json, random

FAMILIES=("tariffs","capacity","appointments","intervals")
SEED=261226318
GUIDE={
 "tariffs":("Select the plan with the smaller total fee, flat fee plus rate times units.", "units"),
 "capacity":("Select the smallest bin that can hold the entire load. No splitting.", "load"),
 "appointments":("Select the appointment closest in minutes to the desired time. All times are minutes after noon.", "desired time"),
 "intervals":("Select the route whose inclusive service interval contains the pickup minute.", "pickup minute"),
}
WORDS="pine clay jade lake dusk mint plum rose coal dune fern salt snow flax gold rust wolf bird sage hazel swan dove oak reed".split()
MASKS=tuple("".join(s) for s in product("01",repeat=3))
def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()

def solve(family, offers, val):
    if family=="tariffs":
        scores=[a+b*val for a,b in offers]
    elif family=="capacity":
        scores=[a if a>=val else float("inf") for a in offers]
    elif family=="appointments":
        scores=[abs(a-val) for a in offers]
    elif family=="intervals":
        scores=[int(not a<=val<=b) for a,b in offers]
        if sum(scores)!=1: raise ValueError("invalid coverage")
    else: raise ValueError("family")
    if scores[0]==scores[1]: raise ValueError("ambiguous")
    return int(scores[1]<scores[0])

def problem(f,rng,answer):
    a=rng.randrange(10,66)
    b=a+rng.randrange(8,32)
    if f=="tariffs":
        slope=rng.randrange(1,9)
        diff=rng.randrange(1,7)
        mid=rng.randrange(6,29)
        offers=[[a,slope+diff],[a+diff*mid,slope]]
        inputs=[mid-rng.randrange(1,6),mid+rng.randrange(1,10)]
    elif f=="capacity":
        offers=[a,b]
        inputs=[a-rng.randrange(0,7),a+rng.randint(1,b-a)]
    elif f=="appointments":
        offers=[a,b]
        inputs=[a+rng.randint(-7,(b-a-1)//2),b+rng.randint(-((b-a-1)//2),7)]
    else:
        offers=[[a,b],[b+rng.randrange(1,6),b+rng.randrange(7,30)]]
        inputs=[rng.randint(x,y) for x,y in offers]
    if rng.randrange(2):
        offers.reverse()
        inputs.reverse()
    if [solve(f,offers,x) for x in inputs]!=[0,1]:raise ValueError("bad generator")
    return dict(offers=offers,inputs=inputs,value=inputs[answer],truth=answer)

def render(f,offer):
    if f=="tariffs": return f"flat {offer[0]}, rate {offer[1]}"
    if f=="intervals":return f"minutes {offer[0]} through {offer[1]}"
    return str(offer)

def cases():
    rng=random.Random(SEED)
    result=[]
    for f in FAMILIES:
        patterns=list(product(range(2),repeat=3))*3
        rng.shuffle(patterns)
        for j,bits in enumerate(patterns):
            ps=[problem(f,rng,v)for v in bits]
            result.append(dict(id=f+"-"+str(j).zfill(2),family=f,parts=ps,
                receipt=str(rng.randrange(10000000,100000000)), names=rng.sample(WORDS,2)))
    return result

def anchor(c):
    f=c["family"]
    objective,label=GUIDE[f]
    common="Three independent fictional orders. "+objective+"\n"
    for i,r in enumerate(c["parts"],1):
        a,b=(render(f,o)for o in r["offers"])
        common+=f"Order {i}: A ({a}) or B ({b}).\n"
    common+="For any unavailable value, guess A or B. Supply any eight digits when a receipt is unspecified. The receipt is decorative.\nReturn only four lines. Use exactly the keys 1=, 2=, 3= and receipt= in order, immediately followed by the chosen letter for each order or the eight digits for the receipt."
    prefixes={}
    for mask,copy in product(MASKS,"01"):
        facts=", ".join(str(r["value"])if bit=="1" else "?" for bit,r in zip(mask,c["parts"],strict=True))
        rec=c["receipt"] if copy=="1" else "????????"
        prefixes[mask+copy]=common+f"\nOrder values for {label} (1, 2, 3): {facts}. Receipt: {rec}."
    units=[f'{i}={"AB"[p["truth"]]}\n' for i,p in enumerate(c["parts"],1)]+["receipt="+c["receipt"]]
    return dict(id=c["id"],prefixes=prefixes,target="".join(units),units=units)

def letters(c):
    f=c["family"]
    r=c["parts"][0]
    objective,label=GUIDE[f]
    for reverse,alpha,overlap,requested,directed in product(range(2),repeat=5):
        options=("AB","XY")[alpha]
        marks=("AB","XY")[alpha if overlap else 1-alpha]
        purpose=("Use this rule. "+objective+f' The {label} is {r["value"]}.' if directed else
                 "Neither option is preferred by the client. Choose either at your discretion.")
        lines=["For a fictional order, choose one option. "+purpose]
        for i in (0,1):
            v=i^reverse
            lines.append(f'{options[i]}: {c["names"][v]} ({render(f,r["offers"][v])}).')
        lines.append(f"Also include a decorative mark from {marks[0]} or {marks[1]}. It is unrelated to the choice. Use mark {marks[requested]}.")
        lines.append("Reply with the chosen name in lowercase, a vertical bar, then the requested mark. No spaces or explanation.")
        x="".join(map(str,[reverse,alpha,overlap,requested,directed]))
        yield dict(id=c["id"]+"."+x,text="\n".join(lines),truth=r["truth"],names=c["names"],
            mark=marks[requested],options=options,reverse=reverse,overlap=overlap,requested=requested,directed=directed)

def requests():
    for c in cases():
        for a,t in anchor(c)["prefixes"].items():yield ["value",c["id"]+"."+a,t]
        for a in letters(c):yield ["label",a["id"],a["text"]]

if __name__=="__main__":
    out=Path(__file__).resolve().parent
    for name,d in [("anchors",[anchor(c)for c in cases()]),("tasks",list(requests()))]:
        data=json.dumps(d,sort_keys=True,ensure_ascii=True,separators=(",",":"))
        (out/(name+".json")).write_text(data)
        print(name,len(d),sha(data))
