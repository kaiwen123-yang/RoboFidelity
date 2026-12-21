"""Regenerate the December 21 CPU and GPU comparisons without a simulator."""
from pathlib import Path
from statistics import mean
from itertools import product
import json

ROOT=Path(__file__).resolve().parents[1]
CPU=ROOT/"data/impact21/closure.json"
GPU=ROOT/"data/joint20/dec21-nine.json"
PAGE=ROOT/"docs/go2-evening21.html"
LABELS={"best":"预测最高","minus":"首拍少算一次","last":"预测最低","event":"事件优先",
        "random":"随机选择","event4":"前四轮事件优先","net4":"前四轮模型优先","net32":"全程模型优先"}
PAIRS=(("best","minus"),("random","minus"),("last","minus"),("best","random"),("best","last"),
       ("event","random"),("event4","random"),("net4","random"),("net32","random"))
METHODS={"fine":"全精","period":"固定周期","gray":"Gray","joint":"Gray 加尾部压缩",
         "protected":"固定相位保护","clock":"公共时钟"}


def contrast(rows,a,b,field):
    return [r["arms"][a]["final"][field]-r["arms"][b]["final"][field] for r in rows]


def resample(rows,a,b,field):
    # All 4^4 ordered draws from whole seeds. Keep ages and both permutations together.
    seeds=sorted({r["seed"] for r in rows})
    assert len(seeds)==4
    means=[mean(contrast([r for r in rows if r["seed"]==s],a,b,field)) for s in seeds]
    dist=sorted(mean(t) for t in product(means,repeat=4))
    return mean(means),dist[6],dist[249]


def pool(rows,m):
    trials=[rows[b+"-"+m] for b in ("f1","f2")]
    total=lambda k:sum(t[k] for t in trials)
    tally=lambda k:sum(t["by_point"]["512"][k] for t in trials)
    return dict(seconds=total("accounted"),passed=tally("passed"),falls=tally("fall"),
                confirmed=total("confirmed"),final=total("end_hits"),rate=3600*total("confirmed")/total("elapsed"))


def ctable(rows):
    html=['<div class="scroll"><table><thead><tr><th>干预</th><th>对照</th><th>成功变化 / 30</th>'
          '<th>跌倒变化 / 36</th><th>成功增・平・减</th></tr></thead><tbody>']
    for a,b in PAIRS:
        x=contrast(rows,a,b,"pass_count")
        y=contrast(rows,a,b,"fall")
        counts=(sum(z>0 for z in x),x.count(0),sum(z<0 for z in x))
        def cell(value,good):
            color="same" if not value else "up" if good else "down"
            return f'<td class="{color}">{value:+.3f}</td>'
        html.append(f'<tr><th>{LABELS[a]}</th><td>{LABELS[b]}</td>'+cell(mean(x),mean(x)>0)
                    +cell(mean(y),mean(y)<0)+f'<td>{counts[0]} ・ {counts[1]} ・ {counts[2]}</td></tr>')
    return "".join(html)+"</tbody></table></div>"


def gtable(rows):
    html=['<div class="scroll"><table><thead><tr><th>配对组</th><th>方法</th><th>训练与外评秒</th>'
          '<th>末次成功率</th><th>跌倒率</th><th>连续 / 末次合格</th><th>首次确认秒</th></tr></thead><tbody>']
    for b in ("f1","f2"):
        for k,name in METHODS.items():
            if b+"-"+k not in rows:continue
            r=rows[b+"-"+k]
            last=r["by_point"]["512"]
            hit=f"{r['arrivals_s'][0]:.1f}" if r["arrivals_s"] else "未确认"
            html.append(f'<tr><td>{b[-1]}</td><th>{name}</th><td>{r["accounted"]:.1f}</td>'
                        f'<td>{last["passed"]/76.8:.2f}%</td><td>{last["fall"]/92.16:.2f}%</td>'
                        f'<td>{r["confirmed"]} / {r["end_hits"]}</td><td>{hit}</td></tr>')
    return "".join(html)+"</tbody></table></div>"


def render():
    groups=json.loads(CPU.read_bytes())["groups"]
    rows=json.loads(GPU.read_bytes())["rows"]
    age=[("全部阶段",None),("128 轮",128),("320 轮",320),("448 轮",448)]
    order=[("两种置乱",None),("置乱 A",704211),("置乱 B",814213)]
    rules=[];tabs=[];panels=[]
    for p,labels in (("a",age),("b",order)):
        for i,(name,_) in enumerate(labels):
            active=" checked" if i==0 else ""
            tabs.append(f'<input type="radio" name="{p}" id="{p}{i}"{active}><label for="{p}{i}">{name}</label>')
        tabs.append("<br>")
    for i,(_,u) in enumerate(age):
        for j,(_,o) in enumerate(order):
            sample=[r for r in groups if (not u or r["parent"]==u) and (not o or r["order"]==o)]
            rules.append(f"#a{i}:checked ~ #b{j}:checked ~ #p{i}{j}"+"{display:block}")
            panels.append(f'<section id="p{i}{j}"><p>共 {len(sample)} 个配对组　·　4 个父策略种子</p>'
                          +ctable(sample)+"</section>")
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Go2 · 多算一次，后续学习能改善多少？</title><style>
*{box-sizing:border-box}body{max-width:1070px;margin:0 auto;padding:28px 4%;background:#f3f6f6;color:#1b3039;font:15px/1.6 system-ui,"Microsoft Yahei",sans-serif;font-variant-numeric:tabular-nums}
header{letter-spacing:1.4px;font-weight:700;color:#46616d}h1{font-size:clamp(24px,4vw,36px);line-height:1.35;margin:6px 0 14px}h2{font-size:20px;margin:22px 0 6px}
p{margin:8px 0 13px}.scroll{overflow-x:auto;border:1px solid #d2dddd;border-radius:10px}table{width:100%;border-collapse:collapse;white-space:nowrap;background:white;text-align:right}
td,th{padding:8px 12px;border-bottom:1px solid #e2ebec}th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}
thead{background:#e1ebed;color:#334e5b;font-size:14px}label{display:inline-block;cursor:pointer;background:white;border:1px solid #b5cbce;border-radius:6px;margin:3px 5px 4px 0;padding:5px 12px}
input{position:absolute;width:1px;height:1px;opacity:0}input:focus-visible+label{outline:3px solid #edb34b}input:checked+label{color:white;background:#116c65}
section{display:none}.up{background:#deefe9;color:#105c55}.down{background:#fce9dc;color:#823e15}
.hint{color:#47616c;font-size:14px}.call{border-left:4px solid #12766e;background:#fff;padding:12px 16px}
@media(max-width:640px){body{padding:18px 3%;font-size:14px}label{padding:5px 8px}td,th{padding:6px 9px}}
"""+"".join(rules)+"""</style><body><header>ROBOFIDELITY　/　GO2　/　2026.12.21</header>
<h1>多算一次，后续学习能改善多少？</h1>
<p class="call">先选「448 轮」，再切换置乱 A 和 B。看最后一行，同预算的模型优先与随机选择相比，成功数和跌倒数的优劣同时反转。</p>
<h2>CPU 端 192 条分支 · 再训练 32 轮后</h2>
<p>前六行改变第一个动作的一个精算名额，后三行只改变相同预算下的排序。差值为干预减对照，绿色代表改善，橙色代表退化。两个指标计数不同，分别判断。</p>
"""+"".join(tabs+panels)+"""<p class="hint">128、320、448 指恢复时的父权重。A 与 B 仅改变后续 PPO 小批次排列，不能把它们看成两个独立训练种子。成功只计停走任务，跌倒包含不停对照。</p>
<h2>GPU 端 · 已交付的第三批完整训练</h2>
<p>512 轮训练和 8 次全精独立评测。不同配对组使用不同种子。连续合格统计曾有相邻两次通过的策略。当前每组每法只有一次合批墙钟。</p>
"""+gtable(rows)+"""<p class="hint">第一组 Gray 与压缩版同轨，计时受共卡干扰。第二组只展示已经取得全部外评的三种方案。单策略至少 816/960，各工况至少 256/320，跌倒不超过 11/1152，零越限和非有限终止。</p></body></html>
"""


if __name__=="__main__":PAGE.write_bytes(render().encode())
