"""Offline Go2 first-block comparisons and paired seed sensitivity."""
from collections import Counter
from pathlib import Path
import json
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/joint20/dec21-first-block.json"
OUT=ROOT/"docs/go2-block1.html"
NAMES={"fine":"全精","period":"固定周期","protected":"原保护时钟","clock":"PublicClock",
       "gray":"Gray","joint":"Gray + 尾部压缩"}


def interval(differences,denominator):
    """Exact empirical paired bootstrap, discrete inverse CDF; eight independent seed IDs."""
    values=Counter({0:1})
    for _ in differences:
        new=Counter()
        for s,n in values.items():
            for diff in differences:
                new[s+diff]+=n
        values=new
    count=0
    ends=[]
    scale=100/(len(differences)*denominator)
    for x,n in sorted(values.items()):
        for q in (.025,.975):
            if count<q*sum_total(differences)<=count+n:
                ends.append(scale*x)
        count+=n
    return [scale*sum(differences),*ends]


def sum_total(differences):
    return len(differences)**len(differences)


def compare(data,arm,ref):
    a,b=data[arm],data[ref]
    assert a["seed_ids"]==b["seed_ids"]
    result={}
    for key,den in (("passed",960),("fall",1152)):
        diff=[a["final"][s][key]-b["final"][s][key] for s in sorted(b["final"])]
        result[key]=interval(diff,den)
    result["saving"]=100*(1-a["accounted"]/b["accounted"])
    result["guard"]=(b["confirmed"]>0 and a["confirmed"]>=b["confirmed"]
                     and result["passed"][0]>=-2 and result["fall"][0]<=0
                     and not any(a["by_point"]["512"][key] for key in ("joint_limit","nonfinite")))
    return result


def stages(y):
    return sum(50*h[0]+100*h[8]+150*sum(h[1:8]) for h in (v["lanes_high"] for v in y["prefix"]))


def build(raw):
    b=raw["block1"]
    display={}
    for key,title in NAMES.items():
        r=b[key]
        display[key]=dict(name=title,secs=r["accounted"],train=r["train"],ev=r["external_s"],
              qual=r["confirmed"],final=r["end_hits"],rate=r["per_observed_h"],
              hit=r["by_point"]["512"]["passed"]/76.8,fall=r["by_point"]["512"]["fall"]/92.16,
              first=r["first_pair"],rows=r["final"],stages=stages(r))
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Go2 首组同起点比较</title><style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f4;color:#152f40;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1120px;margin:auto;padding:28px 20px}section{background:white;border-radius:12px;border:1px solid #d9e2df;padding:22px;margin:18px 0}
header{font-size:13px;letter-spacing:.1em;color:#086754;font-weight:bold}h1{font-size:clamp(22px,3vw,32px);line-height:1.35;margin:12px 0}
h2{font-size:20px;margin:0 0 8px}p{margin:8px 0}small{display:block;color:#4e6573;font-size:13px;margin-top:12px}
select{border:1px solid #adc4bf;color:#114f50;font:inherit;border-radius:6px;padding:4px 12px;margin:4px;background:white}
table{border-collapse:collapse;min-width:680px;width:100%}td,th{padding:8px 7px;border-bottom:1px solid #e4eae9;text-align:right;white-space:nowrap}
thead{background:#eaf3f1}td:first-child,th:first-child{text-align:left}tr.ref{background:#f1f4f6}tr.focus{background:#e5f5ef}
.scroll{overflow-x:auto}.good{color:#00684d}.bad{color:#9c3f20}.band{height:10px;background:#287467;display:inline-block}
.note{padding:12px 15px;background:#f1f6f6;border-left:4px solid #216d6a;margin:14px 0}
a{color:#075b59}@media(max-width:680px){section{padding:12px}main{padding:16px 9px}}
</style><main><header>ROBOFIDELITY　/　D54　·　2026-12-21　·　第一组 8 个独立起点</header>
<h1>同一批策略，少用了多少时间，交付了几份？</h1>
<p>第三批首组 6 种方法各跑满 512 轮，再做八次独立全精评测。共卡实测，每种方法只有一份长训计时。第四、第五批筛选均未启动。</p>
<section><h2>01　比较参照和质量条件</h2>
<label>候选<select id="arm"></select></label><label>参照<select id="ref"></select></label>
<div class="note" id="verdict" aria-live="polite"></div>
<div class="scroll"><table><thead><tr><th>方法</th><th>训练秒</th><th>外评秒</th><th>合计秒</th><th>节时</th><th>末轮成功</th><th>跌倒</th><th>末轮合格</th><th>连续合格</th><th>合格/时</th></tr></thead><tbody id="summary"></tbody></table></div>
<small>节时按固定工作量计算。合格/时为连续合格数除以该组实际经过的小时数，含组内评测间隔，未分摊其他进程占用。颜色表示所选候选和参照。质量条件仅做单组相对核查。</small></section>
<section><h2>02　同起点比较</h2>
<p>成功分母 960，跌倒分母 1152。首次连续确认列显示相邻两次独立外评均通过时的第二个轮次。</p>
<div class="scroll"><table><thead><tr><th>起点</th><th>参照通过数</th><th>候选通过数</th><th>净变化</th><th>跌倒 参照→候选</th><th>连续确认 参照→候选</th></tr></thead><tbody id="seeds"></tbody></table></div>
<small id="work"></small></section>
<section><h2>03　为什么不能把总差额归因于 Newton？</h2>
<div class="scroll"><table><thead><tr><th>训练段</th><th>Gray 循环秒</th><th>加压缩循环秒</th><th>节时</th><th>拆批比例</th></tr></thead><tbody id="pieces"></tbody></table></div>
<p>两条路径的 72 对快照、4096 对训练记录和 1344 对外评信号摘要均一致。原 Gray 后 128 轮与额外 GPU 测试重叠。前 384 轮加压缩慢约 50 秒，后 128 轮快约 439 秒，仍须反序复核。</p></section>
<a href="https://github.com/kaiwen123-yang/RoboFidelity/blob/main/docs/go2-block1.md">分析与数据来源</a>
</main><script>
const data="""+json.dumps(display,ensure_ascii=False,separators=(",",":"))+""";
const pieces="""+json.dumps([[x["loop_s"],y["loop_s"],sum(x["lanes_high"][1:8])/20.48] for x,y in
                             zip(b["gray"]["prefix"],b["joint"]["prefix"],strict=True)])+""";
const el=id=>document.getElementById(id);
const fixed=(x,k=2)=>x.toFixed(k);
const pct=x=>fixed(x)+'%';
const delta=(x,y)=>100*(1-x/y);
const row=(xs,cls='')=>'<tr class="'+cls+'">'+xs.map(x=>'<td>'+x+'</td>').join('')+'</tr>';
function update(){
 const id=el('arm').value,ref=el('ref').value,a=data[id],b=data[ref];
 const why=[];
 if(b.qual===0)why.push('参照无连续合格策略');
 if(a.qual<b.qual)why.push('连续合格数量减少');
 if(a.hit<b.hit-2)why.push('成功率退化超过 2 个百分点');
 if(a.fall>b.fall)why.push('跌倒率上升');
 if(delta(a.secs,b.secs)<15)why.push('固定工作量节时不足 15%');
 el('verdict').textContent=id===ref?'请选择两种不同方法。':a.name+' 相对 '+b.name+' 的固定工作量节时 '+pct(delta(a.secs,b.secs))+'。'+
 (why.length?'本组未通过，'+why.join('、')+'。':'这一组通过相对数值条件，仍不构成正式证明。');
 el('summary').innerHTML=Object.entries(data).map(([k,r])=>row([r.name,fixed(r.train,1),fixed(r.ev,1),fixed(r.secs,1),
 k===ref?'参照':pct(delta(r.secs,b.secs)),pct(r.hit),pct(r.fall),r.final+'/8',r.qual+'/8',fixed(r.rate,3)],
 k===id?'focus':k===ref?'ref':'')).join('');
 const hit=(r,k)=>r.first[k]?.confirm??'—';
 el('seeds').innerHTML=Object.keys(a.rows).map(k=>{const x=a.rows[k],y=b.rows[k],v=x.passed-y.passed;
 return row([k,y.passed,x.passed,'<span class="'+(v>0?'good':'bad')+'">'+(v>0?'+':'')+v+'</span>',y.fall+' → '+x.fall,hit(b,k)+' → '+hit(a,k)])}).join('');
 el('work').textContent='按同一步长批量推进计，串行阶段数为 '+b.stages.toLocaleString()+' → '+a.stages.toLocaleString()+'。它反映两条路径排队的工作结构，不能直接换算成 GPU 时间。';
}
for(const key of ['arm','ref']){
 el(key).innerHTML=Object.entries(data).map(([k,v])=>'<option value="'+k+'">'+v.name+'</option>').join('');
 el(key).onchange=update;
}
el('arm').value='joint';el('ref').value='fine';update();
el('pieces').innerHTML=pieces.map(([x,y,m],i)=>row([(64*i+1)+'–'+(64*i+64),fixed(x,1),fixed(y,1),pct(delta(y,x)),pct(m)])).join('');
</script></html>
"""


if __name__=="__main__":
    doc=json.loads(DATA.read_bytes())
    OUT.write_bytes(build(doc).encode("utf8"))
    for ref in ("fine","period","gray"):
        print(ref,compare(doc["block1"],"joint",ref))
