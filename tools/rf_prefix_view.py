"""Render an offline Go2 prefix audit. No browser/network calls or new experiments."""
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/joint20/dec20-prefix320.json"
OUT=ROOT/"docs/go2-prefix320.html"


def build(d):
    base=d["completed"]["f1-fine"]
    gray=d["prefixes"]["gray"]["blocks"]
    fine=d["prefixes"]["fine"]["blocks"]
    fg=sum(x["seconds"] for x in gray)
    sub=lambda xs:sum(x["substeps"] for x in xs)
    ctrl=base["final"]
    table=[]
    for i,(left,right) in enumerate(zip(fine,gray,strict=True)):
        f,g=fine[:i+1],gray[:i+1]
        c=sum(x["seconds"] for x in f)
        b=sum(x["seconds"] for x in g)
        row=(left["end"],f'{100*(1-sub(g)/sub(f)):.2f}%',f'{100*(1-b/c):.2f}%',
             f'{100*right["mixed"]/2048:.2f}%',f'{left["falls"]} / {right["falls"]}')
        table.append("<tr>"+"".join(f"<td>{x}</td>" for x in row)+"</tr>")
    pairs=[]
    for key,title in [("gray-vs-groups","共享相对固定分组"),("gray-vs-period","Gray 相对周期"),
                      ("joint-vs-gray","加尾部压缩相对 Gray"),("joint-vs-period","组合相对周期"),
                      ("gray-vs-fine","Gray 相对全精")]:
        comp=d["comparisons"][key]
        pairs.append(f'<tr><th>{title}</th>'+''.join(f'<td class="{"pos" if n>0 else "neg"}">{n:+.2f}%</td>'
                     for n in [*comp["delta_pct"],comp["pooled_pct"]])+"</tr>")
    policy=[]
    for s,v in ctrl.items():
        pair=base["first_pair"][s]
        row=[s,v["passed"],v["fall"],"通过" if v["attained"] else "未过",pair["confirm"] if pair else "未确认"]
        policy.append("<tr>"+"".join(f'<td>{v}</td>' for v in row)+"</tr>")
    constants=dict(baseline=base["accounted"],evaluation=base["external_s"],prefix=fg,
                   speed=fg/320,last=gray[-1]["seconds"]/64)
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Go2 计算加速 · 第 320 轮</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f5f4;color:#143147;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1020px;margin:24px auto;padding:12px}h1{font-size:clamp(23px,4vw,34px);line-height:1.3}h2{margin:0;font-size:21px}
header{letter-spacing:.08em;font-size:14px;color:#1d665a;font-weight:700}
section{padding:21px 25px;margin:18px 0;border-radius:12px;background:white;border:1px solid #d8e2e1}
p{margin:10px 0}small{display:block;color:#4b6270;font-size:14px;margin-top:9px}.tab{overflow:auto}table{border-collapse:collapse;width:100%;min-width:570px}
td,th{text-align:right;padding:6px 8px;border-bottom:1px solid #dfe6e9}td:first-child,th:first-child{text-align:left}
thead{background:#eaf3f3}.pos{color:#075e50}.neg{color:#a34120}strong{font-size:24px}
label{font-weight:600;display:block}input{accent-color:#156d67;width:100%;display:block;margin:14px 0}
button{padding:8px 12px;background:#ebf5f4;border:1px solid #c3d4d1;color:#143147;border-radius:6px;margin-right:6px;cursor:pointer}
output{display:block;margin:14px 0;padding:12px 16px;background:#f1f6f8;border-left:5px solid #22676b}
meter{height:18px;width:100%}a{color:#085b68}@media(max-width:550px){section{padding:15px}body{font-size:14px}}
</style><main><header>ROBOFIDELITY　/　D54　·　2026-12-20　·　冻结到第 320 轮</header>
<h1>少算 41.55%，训练循环少用 19.18%</h1>
<p>第三批 8 个配对起点。全精已结束，Gray 尚无外评。第四批正式 18 项仍在等待。此页离线打开，显示固定快照。</p>
<section><h2>01　两条长训的同进度比较</h2>
<p>工作量与时间按从第 1 轮起累计。拆批和跌倒按最近 64 轮统计。训练跌倒不等同于独立评测跌倒。</p>
<div class="tab"><table><thead><tr><th>截至轮次</th><th>少算积分</th><th>循环节时</th><th>Gray 拆批</th><th>训练跌倒　全精 / Gray</th></tr></thead>
<tbody>"""+''.join(table)+"""</tbody></table></div></section>
<section><h2>02　按全精参考，要达到 15% 固定工作量节时还差多少？</h2>
<p>调整后 192 轮平均耗时和八次外评总时间。默认沿用全精评测时间，另预留约 7 秒训练启动与核验。所有输出均为假设情景。</p>
<label for="speed">每轮秒数　<span id="rate"></span></label><input id="speed" type="range" min="9" max="20" step="0.001" value="13">
<button id="avg">前 320 轮均速</button><button id="recent">最近 64 轮均速</button>
<label for="evals">外评总秒数　<span id="ev"></span></label><input id="evals" type="range" min="1500" max="3300" step="0.1" value="2334.2">
<output id="result" aria-live="polite"></output><small>该计算只回答固定 512 轮加外评的时间问题，未计尚无记录的额外校准成本。最快合格基线、连续达标和独占速度仍须单独验证。</small></section>
<section><h2>03　24 轮对照中，哪项改动省了时间？</h2>
<p>采用完整训练进程秒数，正数代表节时。第二组全精约 76% 的进程时间与第四批布局测试重叠。</p>
<div class="tab"><table><thead><tr><th>比较</th><th>第一组</th><th>第二组</th><th>合计</th></tr></thead><tbody>"""+''.join(pairs)+"""</tbody></table></div>
<small>合计先加时间再求比值。相同轨迹比较仅适用于固定分组和共享、同一时钟有无尾部压缩等执行变体。</small></section>
<section><h2>04　全精的控制表现</h2><p>每起点要求至少 816/960，三工况各至少 256/320，跌倒不超过 11/1152，无越限或非有限终止。相邻两次都通过才确认。</p>
<div class="tab"><table><thead><tr><th>起点</th><th>末轮通过数</th><th>跌倒</th><th>末轮</th><th>首次连续确认轮次</th></tr></thead><tbody>"""+''.join(policy)+"""</tbody></table></div></section>
<a href="https://github.com/kaiwen123-yang/RoboFidelity/blob/main/RESEARCH.md">研究口径</a>　·　
<a href="https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-joint-20261220">第三批训练包</a>　·　
<a href="https://github.com/kaiwen123-yang/RoboFidelity/releases/tag/rf-accel-20261220">第四批训练包</a></main>
<script>
const d="""+json.dumps(constants)+""";
const $=id=>document.getElementById(id);
function recalc(){
 const v=Number($('speed').value),e=Number($('evals').value);
 $('rate').textContent=v.toFixed(3); $('ev').textContent=e.toFixed(1);
 const total=d.prefix+192*v+7+e;
 const saving=100*(1-total/d.baseline);
 const threshold=(.85*d.baseline-d.prefix-e-7)/192;
 $('result').textContent='估算总时长 '+(total/3600).toFixed(3)+' 小时，相对全精节时 '+saving.toFixed(2)+'%。若要达到 15%，后续每轮最多 '+threshold.toFixed(2)+' 秒。';
}
for(const id of ['speed','evals']) $(id).oninput=recalc;
$('avg').onclick=()=>{$('speed').value=d.speed; recalc()};
$('recent').onclick=()=>{$('speed').value=d.last; recalc()};
$('avg').click();
</script></html>
"""


if __name__=="__main__":
    OUT.write_bytes(build(json.loads(DATA.read_bytes())).encode("utf8"))
