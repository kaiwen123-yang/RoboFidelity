"""Generate an offline, script-free results explorer from the signed research tables."""
from __future__ import annotations
from pathlib import Path
import sys
import argparse
import html
import statistics as ss

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from tools.rf_quality_report import BASE,check,load
from robofidelity.stages import ORDER,REUSE

NAMES={"event":"接触事件","td":"预计 TD 差","random":"固定随机","physics":"误差分量模型",
    "value":"后续价值","action":"下一动作","boundary":"变号与裁剪","blend":"综合风险","guard":"保守换位",
    "reserve":"动态预留","matched":"同数量随机","initial":"未继续训练","high":"全精","low":"全低档",
    "late128":"末 128 轮精算","early128":"首 128 轮精算","late256":"后半程精算","early256":"前半程精算",
    "ramp":"递增","reverse":"递减","adaptive":"整批自适应","uniform20":"均匀","periodic":"周期",
    "learning":"旧版学习感知"}
SIGNALS={"motion":"机身线速度差","force":"足力差累计量","value":"折扣后续价值差","action":"关节目标变化",
         "adv":"归一化优势变化","sign":"优势变号","clip":"触发裁剪变化","td":"TD 差"}
ARMS=("random","event","td","physics","value","action","boundary","blend","guard","reserve","matched")
REG={"carry":"沿用当前分数","constant":"开发集均值","now":"当前成功与跌倒","plan":"当前成绩＋已知计划",
     "pre_all":"计划＋预测信号","pre_value":"计划＋预测价值差","pre_action":"计划＋预测动作变化",
     "pre_boundary":"计划＋变号与裁剪","measured_kl":"计划＋实测动作 KL","measured_all":"计划＋实测分量",
     "lag_inverse_exploratory":"探索 · 前段波动倒数","lag_adjusted_exploratory":"探索 · 归一化风险"}

CSS="""
:root{font-family:'Segoe UI','Microsoft YaHei',sans-serif;color:#152d3d;background:#f0f4f6;font-size:16px}
*{box-sizing:border-box} body{max-width:1180px;margin:auto;padding:34px 28px 60px}
header{padding:28px 30px;border-radius:15px;background:#133347;color:white}
header b{color:#a9dfcd;letter-spacing:2px;font-size:13px}h1{font-size:clamp(25px,4.4vw,38px);line-height:1.3;margin:15px 0 12px}
header p{color:#d3e4eb;margin:0}p{line-height:1.75}main{margin-top:22px}
h2{font-size:23px;letter-spacing:.3px;margin:3px 0 12px} h3{font-size:18px;margin:3px 0 12px}
p.note,footer{font-size:14px;line-height:1.65;color:#486174}
.box{margin-top:10px;background:white;border:1px solid #d9e4e8;border-radius:14px;padding:24px}
.flow{overflow-x:auto;margin-top:12px}table{min-width:690px;width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse}
td,th{text-align:right;white-space:nowrap;padding:12px 11px;font-size:14px;border-bottom:1px solid #e6eef0}
th{font-weight:600;background:#f1f6f7;color:#345068}td:first-child,th:first-child{text-align:left}
tr.focus td{background:#e7f6f1;color:#105d50;font-weight:600}tr:hover td{background:#edf5fa}
small{color:#6e8392}input[type=radio]{position:absolute;opacity:0;pointer-events:none}
label{display:inline-block;padding:10px 16px;margin:4px 3px 4px 0;border-radius:8px;color:#27465d;border:1px solid #cddce2;
font-size:15px;cursor:pointer;background:white}input:checked+label{background:#14675c;color:white;border-color:#14675c}
input:focus-visible+label{outline:3px solid #daa952;outline-offset:2px}
.tab{display:none} .bar{position:relative;background:linear-gradient(90deg,#d5eee5 var(--w),transparent var(--w));padding:3px 6px;min-width:76px}
footer{margin-top:22px} @media(max-width:740px){body{padding:14px 10px 30px}.box,header{padding:16px}
label{font-size:14px;padding:8px}td,th{padding:10px 8px}}
@media print{body{padding:0;background:#fff}.tab{display:block!important}label{display:none}
.flow{overflow:visible}table{min-width:0}tr{break-inside:avoid}th,td{font-size:10px;padding:4px}.box{break-before:auto}}
"""


def table(head,rows):
    body="<div class='flow'><table><thead><tr>"+"".join(f"<th>{x}</th>" for x in head)+"</tr></thead><tbody>"
    for name,fields,focus in rows:
        cls="focus" if focus else "normal"
        body+=f"<tr class='{cls}'><td>{name}</td>"+"".join(f"<td>{x}</td>" for x in fields)+"</tr>"
    return body+"</tbody></table></div>"


def bar(value,maxval=100):
    return f"<div class='bar' style='--w:{max(0,min(100,value/maxval*100)):.2f}%'>{value:.2f}</div>"


def tabs(group,items,styles):
    controls=content=""
    for i,(label,body) in enumerate(items):
        ident=f"{group}{i}"
        check(ident not in styles,"id")
        styles[ident]=f"#{ident}:checked~.show-{ident}{{display:block}}"
        controls+=f"<input type='radio' name='{group}' id='{ident}' "+("checked" if i==0 else "")+">"
        controls+=f"<label for='{ident}'>{html.escape(label)}</label>"
        content+=f"<section class='tab show-{ident}'>{body}</section>"
    return "<div class='tabs'>"+controls+content+"</div>"


def build():
    risk=load(BASE/"measures.json")["axes"]
    branches=[load(BASE/file) for file in ("interventions.json","late-summary.json")]
    forecast=load(BASE/"forecast.json")
    stages=load(ROOT/"data/stages/learning.json")["groups"]
    styles={}
    risks=[];tasks=[]
    for axis,title in (("N","牛顿容差"),("L","积分步长")):
        metrics=risk[axis]["metrics"]
        rows=[]
        for name,cn in SIGNALS.items():
            d=metrics[name]
            row=[f'{d["n"]:,}',f'{d["auc"]:.3f}',f'{d["within_tick"]["auc"]:.3f}',
                 bar(d["recall_risk_top_quarter"]*100),f'{100*d["low_improvement"]:.2f}']
            rows.append((cn,row,name in ("motion","value")))
        risks.append((title,table(("信号","大误差位置","整体 AUC","同拍 AUC","前四覆盖率 %","本项误差降低 %"),rows)))
        for idx,branch in enumerate(branches):
            stats=branch["results"][axis]["methods"]
            rows=[]
            for name in ("initial",*ARMS,"low","high"):
                r=stats[name];frozen=risk[axis]["policies"].get(name)
                cost=f'{100*frozen["D"]:.3f}' if frozen else "—"
                counts=f'{r["passed"]}/{r["opportunities"]}'
                both=f'{r["passed_both"]}/{r["paired_middle_opportunities"]}' if name!="initial" else "—"
                item=[cost,counts,bar(r["success_pct"]),f'{r["falls"]}/{r["all_worlds"]}',both,
                      f'{r["choice_ms"]:.2f}' if frozen else "—"]
                rows.append((NAMES[name],item,name in ("event","blend","reserve")))
            subtitle="32 轮 · 8 个配对起点" if idx==0 else "64 轮 · 4 个配对复测起点"
            short=table(("方法","单轮 100D ↓","末次通过","成功率 % ↑","跌倒","两次同例通过","分配 ms/拍"),rows)
            tasks.append((title+(" · 32 轮" if idx==0 else " · 64 轮"),f"<h3>{title} · {subtitle}</h3>"+short))
    sections=[]
    sections.append(("动作前风险",'''<h2>哪种误差容易提前发现？</h2>
<p>每组 61,440 个验证位置。大误差指超过开发集的第 90 百分位。整体 AUC 混合时间和策略，同拍 AUC 只在同一时刻的 16 个环境里比较。随机排序的 AUC 为 0.5。</p>'''+
        tabs("risk",risks,styles)+'''<p class="note">前四覆盖率是每拍按低档风险选前四名时覆盖的大误差比例。最后一列改按预测净收益排序，相对全低档估计该项差异的降幅。两列回答不同问题。</p>'''))
    sections.append(("连续训练",'''<h2>同样多的计算，继续训练后表现如何？</h2>
<p>每轮 32 拍，每拍 16 个环境。等预算方法每轮精算 128 次。未继续训练、全精和全低档是参照。动态预留会改变每拍的数量，同数量随机只打乱对象。</p>'''+
        tabs("trial",tasks,styles)+'''<p class="note">100D 为所有冻结窗口上的平均相对平方偏差乘 100，沿用同一张单轮诊断表，不能当作控制成功率。两次同例通过只统计中点和末次均通过的同一场景。两套复测的训练轨迹和评测场景不同。每拍分配耗时是 CPU 诊断实现的参考值。</p>'''))
    forecasts=[]
    for step in (384,128,256,448):
        scores=forecast["results"][f"{step}-512"]
        rows=[]
        for method,cn in REG.items():
            y=scores["success"]["stats"][method]
            ref=scores["success"]["stats"]["plan"]["mae"]
            fields=[f'{y["mae"]:.2f}',f'{y["mae"]-ref:+.2f}',f'{y["rmse"]:.2f}',f'{scores["fall"]["stats"][method]["mae"]:.2f}',
                    f'{sum(x<0 for x in y["seed_delta"].values())}/4']
            rows.append((cn,fields,method in ("plan","pre_all")))
        forecasts.append((f"{step} → 512",table(("预测输入","成功率 MAE ↓","相对计划","成功率 RMSE","跌倒率 MAE ↓","改善种子"),rows)))
    sections.append(("长期回测",'''<h2>误差指标能否预测第 512 轮的控制表现？</h2>
<p>用 24 个开发样本拟合，在留出种子与留出方案的 32 个样本上回测。数值以百分点计。负的相对差表示比当前成绩加计划预算的基线更准确。</p>'''+
        tabs("forecast",forecasts,styles)+'''<p class="note">主检验是 384 → 512。其他时点及标注探索的输入作敏感性检查。既有末评在设计前已知，结果按历史回测解读。</p>'''))
    curves=[]
    for field,title,den in (("strict","严格成功率",76.8),("fall","跌倒率",92.16)):
        rows=[]
        for name in (*REUSE,*ORDER):
            r=stages[name]
            cells=[f'{r["curve"][str(k)][field]/den:.1f}' for k in range(64,513,64)]
            rows.append((NAMES[name],cells+[f'{r["confirmed"]}/8'],name in ("high","adaptive","reverse")))
        curves.append((title,table(("训练轮次",*map(str,range(64,513,64)),"连续达标"),rows)))
    sections.append(("原 512 轮",'''<h2>旧队列 · 14 种方案的独立控制评测</h2>
<p>下表只包含原 GPU 队列，按 8 个训练起点合并。显示百分比，最后一列为各自连续两次通过全部门槛的起点数。</p>'''+
        tabs("curves",curves,styles)))
    content=tabs("view",[(title,"<article class='box'>"+body+"</article>") for title,body in sections],styles)
    return """<!doctype html><html lang="zh-CN"><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>RoboFidelity · 误差与学习质量</title><style>"""+CSS+"\n".join(styles.values())+"""</style>
<header><b>ROBOFIDELITY　/　GO2　/　2026.12.18</b><h1>一次物理误差，能预测之后的控制表现吗？</h1>
<p>动作前识别、同预算连续训练、历史回测与独立验收分开查看。选择页签可切换实验。</p></header><main>"""+content+"""</main>
<footer>数据来自 D54 仿真。独立统计单位为训练种子，同一策略的重复场景和更新窗口不能视为独立训练。表头箭头表示更优方向。此页不需要联网。</footer></html>\n"""


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--write",action="store_true")
    p=a.parse_args()
    out=ROOT/"docs/quality-explorer.html"
    data=build()
    if p.write:
        with out.open("x",encoding="utf8",newline="\n") as f:f.write(data)
    else:check(out.read_text(encoding="utf8")==data,"stale explorer")
