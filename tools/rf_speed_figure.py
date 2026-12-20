"""Draw the measured solver occupancy tail and the cost of doing both resolutions."""
from pathlib import Path
from html import escape
import json
import argparse

BASE=Path(__file__).resolve().parents[1]/"data/speed20"


def read(name):
    return json.loads((BASE/"gpu"/(name+".json")).read_bytes())


def figure():
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="522" viewBox="0 0 1160 522" role="img" aria-labelledby="title desc">',
         '<title id="title">Go2 物理求解的两个成本来源</title>',
         '<desc id="desc">第十轮 Newton 只剩约 21 个活跃世界。共享同档工作减少串行执行，但仍比整批全精慢。</desc>',
         '<rect width="1160" height="522" fill="#f6f7f5"/>',
         '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#142e40">']
    def text(x,y,s,size=15,bold=False,color="#142e40",anchor="start"):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}">{escape(s)}</text>')
    def rect(x,y,w,h,c):
        out.append(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h}" fill="{c}"/>')
    teal="#0a746b";navy="#274760";orange="#b65520";gray="#536b76"
    text(34,36,"ROBOFIDELITY   /   D54   /   GO2   /   2026.12.20",14,True,teal)
    text(34,80,"逐个世界提前收敛，整批仍要继续计算",28,True)
    rect(34,98,1090,2,navy)
    text(34,140,"A   每次 Newton 迭代仍在求解的世界",19,True)
    text(34,167,"4,096 世界 · 200 个物理子步 · 逐次平均",14,False,gray)
    data=read("stages-4096")
    steps=[r["active"] for v in data["records"] for r in v["steps"]]
    for j,i in enumerate((1,2,3,4,5,6,8,10,12)):
        active=sum(r[i-1] if len(r)>=i else 0 for r in steps)/len(steps)
        y=194+27*j
        text(66,y+12,str(i),15,False,gray,"end")
        rect(80,y,360,14,"#e1e9e8")
        rect(80,y,360*active/4096,14,teal)
        text(505,y+12,f"{active:,.1f}",15,True,navy,"end")
    rect(550,122,1,323,"#c3cece")
    text(588,140,"B   动态名单的实际 GPU 用时",19,True)
    text(588,167,"20 个独立反馈单元的合计 · 毫秒 · 越低越好",14,False,gray)
    for j,u in enumerate((128,384)):
        times=read(f"pool-c02-high-{u}-1")["ms"]
        top=198+122*j
        text(588,top,f"第 {u} 轮名单",15,True,navy)
        for i,(key,label,c) in enumerate([("separate","逐策略",navy),("shared","合批混合",orange),("fine","整批全精",teal)]):
            y=top+14+27*i
            text(588,y+12,label,14)
            rect(671,y,347*times[key]/4400,14,c)
            text(1113,y+13,f"{times[key]:,.1f}",15,True,c,"end")
    text(34,469,"已结束的世界按零计；活跃比例不等于硬件利用率。",14,False,gray)
    text(588,469,"逐策略和合批混合的名单相同。整批全精的工作量不同。",14,False,gray)
    text(34,501,"共享 GPU 下的工程测量。物理图分段与调度回放独立进行，均不表示完整训练达到同一质量的时间。",14,False,gray)
    out.append("</g></svg>")
    return "\n".join(out)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    dest=BASE/"bottleneck.svg"
    if a.check:
        if dest.read_text(encoding="utf8")!=figure():raise ValueError("figure drift")
    else:dest.write_text(figure(),encoding="utf8",newline="\n")
