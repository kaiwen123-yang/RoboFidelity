"""Generate the standalone matched-seed browser from a read-only Go2 score snapshot."""
from pathlib import Path
import json
import argparse

ROOT=Path(__file__).resolve().parents[1]
HTML=r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Go2 配对复核 · RoboFidelity</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f6f1;color:#192d38;font:15px/1.65 "Microsoft YaHei",sans-serif}
main{max-width:1220px;margin:auto;padding:3vw}header{border-top:5px solid #123446;padding:16px 0 12px}
small,.small{color:#526675;font-size:13px}header small{letter-spacing:2px}h1{font-size:clamp(24px,3vw,41px);font-weight:700;margin:12px 0 0;line-height:1.3}
h2{font-size:19px;margin:0 0 8px}p{margin:6px 0 15px}section{background:white;border:1px solid #d6dfdd;border-radius:10px;margin:14px 0;padding:18px}
select,button{color:#123446;padding:7px 10px;background:white;border:1px solid #a5b4b6;border-radius:5px;font:inherit;cursor:pointer}
button:hover,button:focus-visible,select:focus-visible{outline:2px solid #b15d32}label{display:inline-block;margin:4px 10px 8px 0}
.scroll{overflow-x:auto}table{border-collapse:collapse;text-align:right;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{padding:6px 7px;border-bottom:1px solid #dfe6e4}th{color:#385262;font-size:13px;font-weight:500}td:first-child,th:first-child{text-align:left}
tr:hover{background:#f2f6f4}.tile{width:100%;border-radius:3px;padding:5px 4px;font-size:13px;border:none;font-weight:bold}
#heat td{padding:2px}#heat th{padding:4px}#heat td:first-child{font-size:13px;width:132px}#heat td:nth-child(10){border-left:4px solid white}
#detail{background:#edf3f2;padding:12px;margin-top:14px;border-left:4px solid #126f6a;min-height:64px}
.cards{display:grid;gap:1px;grid-template-columns:repeat(4,1fr);background:#d6dfdd;margin:10px 0}
.cards div{background:#f5f8f8;padding:12px}.cards b{font-size:25px;display:block}#pair td{padding:4px 7px}
.track{display:flex;align-items:center;min-width:175px}.track div{height:10px;width:50%}.track div:first-child{border-right:1px solid #4d666e}
.track span{height:10px;display:block}sup{color:#955329}a{color:#156765}footer{padding:14px;text-align:center}
@media(max-width:700px){.cards{grid-template-columns:1fr 1fr}section{padding:12px}.cards b{font-size:21px}}
</style>
<main><header><small>ROBOFIDELITY　/　GO2　/　2026.12.20</small>
<h1>控制成绩相近，失败方式也相同吗？</h1><p id="intro"></p></header>
<section><h2>同一起点下，谁学得更好？</h2><p class="small">只取两组共有的训练种子。差值用左侧方案减右侧方案，成功率越高越好，跌倒率越低越好。</p>
<label>方案　<select id="left"></select></label><label>对照　<select id="right"></select></label><button id="swap">交换</button>
<div class="cards" id="cards"></div><div class="scroll"><table id="pair"></table></div>
<p class="small">条形按 ±100 个百分点显示。两组的失败条件按固定次序归类，最后一列是通过其他条件、却没有有效换支的例数之差。跌倒分母包含不停对照。</p></section>
<section><h2>看每个种子，而非只看平均值</h2><label>显示　<select id="metric"><option value="passed">严格成功率</option><option value="fall">跌倒率</option><option value="exchange">仅剩换支未过的比例</option><option value="before">停前进度失败比例</option><option value="settle">停稳失败比例</option><option value="restart">重启失败比例</option></select></label>
<span class="small">列号为 941001–941016 末两位。颜色从浅到深表示数值从低到高。点击格子查看原始计数。</span>
<div class="scroll"><table id="heat"></table></div><div id="detail" aria-live="polite"></div></section>
<section><h2>以完成一波为计时单位</h2><p class="small">每波八份策略，4,096 个训练世界。秒数含本波训练和八次独立评测。连续达标按相邻快照检查，不要求最后一轮达标。</p>
<div class="scroll"><table id="cost"></table></div></section>
<footer class="small">冻结快照 · CPU 诊断不计入严格成功率 · 数据内嵌，可离线使用</footer></main>
<script type="application/json" id="snapshot">__PAYLOAD__</script>
<script>
const by=id=>document.getElementById(id), data=JSON.parse(by('snapshot').textContent),rows=data.rows, S=data.summary
const names={high:'全精',coarse:'全粗',loose:'全松',event:'事件',random:'随机',td:'TD',outcome:'行为',guard:'联合保护'}
function name(k){let p=k.split('_');return p.length==1?names[k]:(p[0]=='N'?'容差 · ':'步长 · ')+names[p[1]]}
const arms=Object.keys(S.table).sort((a,b)=>S.table[b].rates.passed-S.table[a].rates.passed)
const find=(a,s)=>rows.find(r=>r.arm==a&&r.seed==s),pp=x=>(x>0?'+':'')+x.toFixed(2),rate=(r,k)=>100*r.final[k]/(k=='fall'?1152:960)
by('intro').textContent=S.waves+' 波完成外评，'+rows.length+' 份 512 轮策略，共 '+S.seeds.length+' 个训练起点。全精只有第一批，缺失的第二批标为 NA。'
for(let id of ['left','right']){by(id).innerHTML=arms.map(k=>'<option value="'+k+'">'+name(k)+'</option>').join('');by(id).onchange=compare}
by('left').value='N_guard';by('right').value='N_event';by('swap').onclick=()=>{let a=by('left').value;by('left').value=by('right').value;by('right').value=a;compare()}
function compare(){
 const a=by('left').value,b=by('right').value, pairs=S.seeds.map(s=>[find(a,s),find(b,s)]).filter(p=>p.every(Boolean))
 let html='<tr><th>训练种子</th><th>方案通过</th><th>对照通过</th><th>成功差</th><th style="text-align:center">对照较好　│　方案较好</th><th>跌倒差</th><th>换支失败差</th></tr>'
 let success=0,falls=0,wins=0
 for(let [l,r] of pairs){let d=rate(l,'passed')-rate(r,'passed'),f=rate(l,'fall')-rate(r,'fall');success+=d;falls+=f;wins+=Number(d>0)
 html+='<tr><td>'+l.seed+'</td><td>'+l.final.passed+'/960</td><td>'+r.final.passed+'/960</td><td>'+pp(d)+'</td><td><div class="track"><div><span style="float:right;background:#bf5c31;width:'+Math.max(-d,0)+'%"></span></div><div><span style="background:#167a72;width:'+Math.max(d,0)+'%"></span></div></div></td><td>'+pp(f)+'</td><td>'+(l.final.exchange-r.final.exchange)+'</td></tr>'}
 by('pair').innerHTML=html;by('cards').innerHTML=[['配对种子',pairs.length],['成功差 · 百分点',pp(success/pairs.length)],['跌倒差 · 百分点',pp(falls/pairs.length)],['成功数更高',wins+' / '+pairs.length]].map(x=>'<div>'+x[0]+'<b>'+x[1]+'</b></div>').join('')
}
function heat(){
 let k=by('metric').value,html='<tr><th>方法 / %</th>'+S.seeds.map(s=>'<th>'+String(s).slice(-2)+'</th>').join('')+'</tr>'
 for(let a of arms){html+='<tr><td>'+name(a)+'</td>'+S.seeds.map(s=>{
 let r=find(a,s);if(!r)return '<td>NA</td>';let v=rate(r,k),c=k=='passed'?'173,48%':'20,65%'
 return '<td><button class="tile" onclick="selectCell(\''+a+'\','+s+')" style="background:hsl('+c+','+(96-.67*v)+'%);color:'+(v>61?'white':'#152b36')+'">'+v.toFixed(1)+'</button></td>'}).join('')+'</tr>'}
 by('heat').innerHTML=html
}
function selectCell(a,s){let r=find(a,s),v=r.final
 by('detail').textContent=name(a)+'　'+s+'　严格通过 '+v.passed+'/960，跌倒 '+v.fall+'/1,152。直行、立即转、延迟转分别通过 '+[v.straight,v.now,v.lag30].join('、')+'，每项分母 320。未完成 '+v.unfinished+'，停前 '+v.before+'，停稳 '+v.settle+'，重启 '+v.restart+'，换支 '+v.exchange+'。连续达标轮次 '+(r.confirmed?r.confirmed.join('、'):'无')+'。'}
by('cost').innerHTML='<tr><th>训练方法</th><th>种子</th><th>成功 %</th><th>跌倒 %</th><th>末轮达标</th><th>连续达标</th><th>训练秒</th><th>含外评秒</th></tr>'+arms.map(a=>{let d=S.table[a];return '<tr>'+[name(a),d.n,d.rates.passed.toFixed(2),d.rates.fall.toFixed(2),d.hits,d.confirmed,Math.round(d.train),Math.round(d.cost)].map(x=>'<td>'+x+'</td>').join('')+'</tr>'}).join('')
by('metric').onchange=heat;heat();compare();selectCell('N_guard',941001)
</script></html>
"""


def build(source):
    data=json.loads(source.read_bytes())
    slim=dict(summary={k:data["summary"][k] for k in ("waves","table","seeds")},
              rows=[{k:r[k] for k in ("arm","seed","final","confirmed")} for r in data["rows"]])
    template=HTML
    if slim["summary"]["waves"]==26:
        if len(slim["rows"])!=208 or len({(r["arm"],r["seed"]) for r in slim["rows"]})!=208:
            raise ValueError("incomplete paired grid")
        template=template.replace("全精只有第一批，缺失的第二批标为 NA。","13 组各 16 个共同起点，含第二批全精。")
    return template.replace("__PAYLOAD__",json.dumps(slim,separators=(",",":")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    p.add_argument("--complete",action="store_true")
    args=p.parse_args()
    path=ROOT/("docs/go2-complete.html" if args.complete else "docs/go2-screening.html")
    text=build(ROOT/("data/balance20/screening.json" if args.complete else "data/audit20/go2.json"))
    if args.check:
        if path.read_text(encoding="utf8")!=text:raise ValueError("snapshot drift")
    else:path.write_text(text,encoding="utf8",newline="\n")
