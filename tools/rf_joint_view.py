"""Build a standalone, no-network comparison view with selectable cost estimates."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/joint20"
OUT=ROOT/"docs/joint20.html"
SIZES=(512,1024,2048,4096)
MODES=("gate128","line128","quad32","quad128","quad512","quad1024","stride32","stride64")
VIEWS=(("median","配对中位数","逐轮比较候选与原版耗时比，取中位数。预登记以 4096 世界这一列选择进入短训的四内核方案。"),
       ("pooled","总耗时","汇总各轮耗时再求比值，较慢的计时轮影响更大。"),
       ("reverse","正反序配对","相邻两轮反转方法次序。先对耗时比取几何平均，再取各对的中位数。"))


def build():
    raw=json.loads((DATA/"width.json").read_bytes())
    cost=json.loads((DATA/"cost.json").read_bytes())
    prior=cost["prior_four"]
    grid=raw["grid"]
    options=[]
    tables=[]
    for i,(metric,label,detail) in enumerate(VIEWS):
        options.append(f'<input type="radio" name="stat" id="{metric}" '+("checked" if i==0 else "")+
                       f'><label for="{metric}">{label}</label>')
        out=[f'<section class="{metric}"><p>{detail}</p><div class="scroll"><table><thead><tr><th>CUDA 方案</th>']
        for n in SIZES:
            out.append(f'<th>{n} 世界</th>')
        out.append('</tr></thead><tbody>')
        for key in MODES:
            out.append(f'<tr><th>{key}</th>')
            for n in SIZES:
                row=grid[str(n)].get(key)
                if row is None:
                    out.append('<td class="muted">沿用原版</td>')
                    continue
                v=row[metric+"_pct"]
                shade="18,122,102" if v>0 else "184,76,35"
                hue="#06584a" if v>0 else "#873213"
                count=(f'{row["reverse_wins"]}/{row["blocks"]//2} 对胜出' if metric=="reverse" else
                       f'{row["wins"]}/{row["blocks"]} 轮胜出')
                out.append(f'<td style="background:rgba({shade},{min(.29,.035+abs(v)*.021):.3f});color:{hue}">'
                           f'<strong>{v:+.2f}%</strong><small>{count}</small></td>')
            out.append('</tr>')
        out.append('</tbody></table></div></section>')
        tables.append("".join(out))
    bars=[]
    for k,title in (("protected","公共阈值"),("matched","同量置换"),("period","固定周期"),("fine","全精"),("coarse","全粗")):
        r=prior[k]
        bars.append(f'<div class="bar"><b>{title}</b><i style="--w:{r["seconds"]/5.5:.2f}%"></i>'
                    f'<b>{r["seconds"]:.1f} 秒</b><span>{r["split"]} 拆批</span></div>')
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>RoboFidelity · 合批与求解耗时</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f2;color:#183240;font:16px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1040px;margin:auto;padding:35px 22px}article{background:white;border:1px solid #d7dfdc;padding:22px 26px;margin:22px 0;border-radius:13px}
h1,h2,p{margin:0 0 12px}h1{font-size:clamp(23px,3.7vw,34px)}h2{font-size:21px}header,b{font-weight:650}
header{letter-spacing:.08em;color:#166655;font-size:14px;margin-bottom:8px}p,small,.muted,span{color:#506676}
label{display:inline-block;border:1px solid #d7dfdc;padding:7px 13px;border-radius:8px;margin:0 6px 8px 0;cursor:pointer}
input{position:absolute;opacity:0}input:checked+label{color:white;background:#124c55}input:focus-visible+label{outline:3px solid #ce772a}
section{display:none}#median:checked~.median,#pooled:checked~.pooled,#reverse:checked~.reverse{display:block}
.scroll{overflow-x:auto}table{width:100%;min-width:580px;border-spacing:4px;table-layout:fixed}td,th{text-align:center;padding:5px 3px;border-radius:4px}
td small{display:block;font-size:12px}th:first-child{text-align:left;font-family:monospace;font-size:15px}
.bar{display:grid;align-items:center;grid-template-columns:80px 1fr 82px 86px;gap:12px;margin:9px 0}
i{display:block;height:13px;background:linear-gradient(90deg,#276e77 var(--w),#edf1f1 var(--w));border-radius:4px}
.bar:first-of-type i{background:linear-gradient(90deg,#1a8969 var(--w),#edf1f1 var(--w))}
aside{padding:14px 0 0;font-size:14px}a{color:#0d5f60}@media(max-width:600px){main{padding:19px 10px}article{padding:14px 10px}.bar{font-size:13px;gap:6px;grid-template-columns:58px 1fr 66px 64px}label{font-size:14px;padding:6px}}
</style><main><header>ROBOFIDELITY　/　GO2　·　D54　·　2026.12.20</header>
<h1>合批省了多少时间，求解器又省了多少？</h1>
<p>共享显卡上的工程对照。下列时钟与内核来自不同试验，两个百分比不能直接相加。</p>
<article><h2>01　等积分量下，公共阈值比置换少用 141.3 秒</h2>
<p>四组各 8 轮 PPO，每组 8 个策略。前两行各执行 273,920,000 次积分，时间包含首轮。固定周期使用的积分数更少。</p>
"""+''.join(bars)+"""
<aside>公共阈值相对置换累计节时 26.16%，相对固定周期多用 8.64%。改变精算时刻也改变学习轨迹。</aside></article>
<article><h2>02　Newton 内核的收益取决于批宽和计时口径</h2>
<p>每个计时间隔含 200 个相同物理子步。绿色正值表示节时，橙色负值表示变慢。可切换三种统计方式。</p>
"""+''.join(options)+''.join(tables)+"""
<aside>quad1024 压缩尾部四个内核，保留原版 Cholesky。4096 世界时，节时中位数为 2.44%，按总时间计为 0.59%。2048 世界时两种口径均变慢。</aside></article>
<article><h2>03　同一批 8 个策略，合批能否保留训练结果？</h2>
<p>两轮集成测试中，固定两组需执行 133 组，允许跨组共享后需 68 组。三条路径的动作、训练字段、优化状态与随机流一致，均有两次线搜索警告。此处组合使用 quad128。完整训练候选由后续复验另选。</p>
<a href="https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/joint20.md">方法与判断条件</a>　·　
<a href="https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-joint-20261220">查阅正式训练及外评发布件</a></article></main></html>
"""


if __name__=="__main__":
    OUT.write_bytes(build().encode())
