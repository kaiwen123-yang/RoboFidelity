"""Build a standalone, offline Go2 scheduling and qualification view."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/joint20/dec21-clock2.json"
TARGET=ROOT/"docs/go2-clock2.html"
NAMES={"f2-clock":"第二组 · 公共时钟","f2-protected":"第二组 · 固定相位",
       "f1-clock":"第一组 · 公共时钟","f1-joint":"第一组 · Gray 加尾部压缩",
       "f1-gray":"第一组 · Gray","f1-protected":"第一组 · 固定相位",
       "f1-period":"第一组 · 固定周期","f1-fine":"第一组 · 全精"}

STYLE="""
*{box-sizing:border-box}body{background:#f3f6f6;color:#1b3039;margin:auto;padding:25px 4%;max-width:1140px;font:15px/1.6 system-ui,"Microsoft Yahei",sans-serif;font-variant-numeric:tabular-nums}
h1{margin:6px 0;font-size:clamp(24px,4vw,36px);line-height:1.3}h2{font-size:20px;margin:20px 0 8px}p{margin:8px 0 15px}
header,small,.note{color:#536b73}header{letter-spacing:1px;font-weight:700;font-size:13px}
details{background:white;border:1px solid #cedbdc;border-radius:12px;margin:10px 0;padding:0 18px 0}
summary{cursor:pointer;padding:14px 0;font-size:17px;font-weight:650}summary:focus-visible{outline:3px solid #eaac5b}
summary span{float:right;color:#146c69;font-weight:500;font-size:14px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(143px,1fr));gap:8px;margin-bottom:18px}
.kpis div{background:#eef6f5;padding:12px 14px;border-radius:8px}.kpis b{display:block;font-size:24px;color:#116c65}
.grid{display:grid;grid-template-columns:68px minmax(120px,1fr) 112px;align-items:center;gap:9px;margin:6px 0}
.bar{background:#e7eeef;height:16px;display:flex;border-radius:2px;overflow:hidden}
i{display:inline-block;height:100%;background:#177672}i.extra{background:#e99e44}
.key{width:10px;height:10px;margin:0 5px 0 10px}.grid b{text-align:right;font-size:14px;font-weight:500}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right;font-size:14px}
th,td{padding:7px 10px;border-bottom:1px solid #dfebec}th{color:#46616d;background:#f4f7f9;font-weight:600}
th:first-child,td:first-child{text-align:left}.yes{color:#116c65;background:#e7f6ef;font-weight:700}.loss{color:#974b27;background:#fff1e7}
footer{font-size:13px;margin-top:20px;color:#536b73}a{color:#116c65}
@media(max-width:620px){body{padding:16px 3%}summary span{display:block;float:none}details{padding:0 10px}.grid{grid-template-columns:50px 1fr 93px;font-size:12px}.grid b{font-size:12px}}
@media print{body{background:white}details{break-before:page}}
"""


def show(key,row):
    n=32*row["updates"]
    floor=row["minimum"]["32"]["mixed"]
    split=row["mixed"]
    label="完整 512 轮" if n==16384 else "前 448 轮 · 尚无独立评测"
    cells=[("精算占比",f'{sum(row["high"])*100/8/n:.2f}%'),("实际拆批",f"{split:,}"),
           ("至少拆批",f"{floor:,}"),("最多可少拆",str(split-floor))]
    if "confirmed" in row:cells.append(("连续达标",str(row["confirmed"])+" / 8"))
    cards="".join(f"<div>{k}<b>{v}</b></div>" for k,v in cells)
    parts=[]
    for p in row["parts"]:
        a,b=p["min32"],p["mixed"]
        parts.append(f'<div class="grid"><span>第 {p["end"]} 轮</span><div class="bar">'
          f'<i style="width:{a/20.48:.4f}%"></i><i class="extra" style="width:{(b-a)/20.48:.4f}%"></i>'
          f'</div><b>{a:,} / {b:,}</b></div>')
    opening=" open" if key=="f2-clock" else ""
    head=f"""<details{opening}><summary>{NAMES[key]}<span>{label}</span></summary>
<div class="kpis">{cards}</div><strong>每 64 轮共 2048 拍</strong>
<small><i class="key"></i>拆批下界<i class="key extra"></i>最多可少拆的拍数　右侧为下界 / 实际</small>
{''.join(parts)}
<p class="note">下界只固定同一轮内各自的精算次数，放宽了因果顺序和欠账限制。色条长度表示拍数，不表示 GPU 时间。</p>"""
    if "passes" not in row:return head+"</details>"
    body=[]
    for i,seed in enumerate(row["seed_ids"]):
        hits=[]
        for u in (384,448,512):
            success,falls,ok=row["passes"][str(u)][str(seed)]
            color="yes" if ok else "loss" if falls>11 else ""
            hits.append(f'<td class="{color}">{success} / {falls} {"✓" if ok else ""}</td>')
        first=next((u for u in range(128,513,64)
                    if all(row["passes"][str(v)][str(seed)][2] for v in (u-64,u))),"—")
        body.append(f'<tr><td>{seed}</td><td>{100*row["high"][i]/n:.1f}%</td>'
                    f'<td>{row["parts"][-1]["high"][i]/20.48:.1f}%</td>{"".join(hits)}<td>{first}</td></tr>')
    return head+f"""<strong>各策略的独立全精评测</strong><div class="scroll"><table>
<tr><th>策略种子</th><th>全程精算</th><th>末 64 轮精算</th><th>第 384 轮</th><th>第 448 轮</th><th>第 512 轮</th><th>首次连续确认轮</th></tr>
{''.join(body)}</table></div>
<p class="note">每格为成功数 / 跌倒数，分母分别为 960、1152。✓ 表示本次通过全部条件，橙底表示跌倒超限。首次连续确认取相邻两次都合格的第二个检查点。</p></details>"""


def render():
    data=json.loads(DATA.read_bytes())["rows"]
    panels="".join(show(k,data[k]) for k in NAMES)
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Go2 · 精算、拆批与控制交付</title><style>{STYLE}</style></head>
<body><header>ROBOFIDELITY　/　GO2　/　2026.12.21　D54</header>
<h1>调整时钟，还能省掉多少拆批？</h1>
<p>第二组公共时钟的 7772 次拆批中，至少 7378 次来自各策略精算名额不同。在保持每轮名额的前提下，最多能少拆 394 次。即使同一策略曾经连续合格，末轮仍可能退化。</p>
<h2>展开任意两项，比较同组训练</h2>{panels}
<footer>8 份策略各有 512 个世界。每拍有策略选择不同精度就记一次拆批。全精、固定周期没有拆批。每个面板至少 256/320，总成功至少 816/960，跌倒至多 11/1152，零越限与非有限终止。所有计时来自共卡实验。<br>
<a href="go2-clock2.md">研究复盘</a>　<a href="../data/joint20/dec21-clock2.json">复算数据</a></footer></body></html>
"""


if __name__=="__main__":
    TARGET.write_bytes(render().encode())
