"""Render the verified long-run aggregates to a standalone, script-free SVG."""
from pathlib import Path
import argparse
import csv
import io
import json
from xml.sax.saxutils import escape
from long_results import ROOT, OUT, STAGES, ARMS, tables

FIGURE = ROOT / "docs" / "figures" / "v3-long.svg"


def render(products):
    rates=json.loads(products["summary.json"])
    windows=list(csv.DictReader(io.StringIO(products["windows_8013.csv"].decode())))
    series={a:[float(w["speed_mae"])*1e3 for w in windows if w["arm"]==a] for a in ARMS}
    assert all(len(v)==16 for v in series.values())
    assert all(0<=x<180 for v in series.values() for x in v)
    stages=[s for s in ("reference","long-A","long-F") if s in rates]
    colors={"reference":"#62758a","long-F":"#007560","long-A":"#275bbb"}
    curves=["#007560","#275bbb","#ad5506","#843c99"]
    labels={"reference":"Reference 4×1","long-F":"F 3×8","long-A":"A 1×4"}
    items=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 704" width="1040" height="704" role="img">',
           '<title>V3 • Throughput, completion time and matched speed error</title>',
           '<desc>One GPU. One wave per layout. Each policy completed 512 updates. '
           'The four paired traces at seed 8013 are identical within each learning objective.</desc>',
           '<rect width="1040" height="704" fill="#ffffff"/>',
           '<g font-family="Arial, Helvetica, sans-serif" fill="#143042">']
    def txt(x,y,text,size=17,color="#173649",bold=400,align="start"):
        items.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{bold}" text-anchor="{align}">{escape(str(text))}</text>')
    def box(x,y,w,h,fill):
        items.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="4" fill="{fill}"/>')
    txt(32,37,"V3   /   512 updates per policy",25,bold=700)
    txt(1008,36,"Go2     •     1 × RTX PRO 6000     •     fixed solver",16,"#52687a",align="end")
    txt(32,66,"One measured wave per layout. F trains six times as many policies as the reference.",18)
    for x,label,var,scale,unit in [(32,"Card throughput   ↑","steady_rate",27000,"decisions/s"),
                                  (538,"Full wave duration   ↓","wall_s",8600,"minutes")]:
        txt(x,111,label,20,bold=700)
        txt(x,135,unit,15,"#52687a")
        for i,stage in enumerate(stages):
            y=169+i*39
            num=rates[stage][var]
            txt(x,y,labels[stage],16)
            box(x+126,y-16,261,17,"#edf2f6")
            box(x+126,y-16,261*num/scale,17,colors[stage])
            txt(x+465,y,f"{num:,.0f}" if var=="steady_rate" else f"{num/60:.2f}",17,colors[stage],700,"end")
    box(32,274,976,55,"#eaf6f3")
    txt(50,308,f'F / reference    {rates["long-F"]["steady_gain"]:.2f}× throughput      •      {rates["long-F"]["wave_wall_ratio"]:.2f}× wave duration      •      4 paired policies',19,"#00534a",700)
    txt(32,368,"Mean speed tracking error (mm/s)     ↓",20,bold=700)
    txt(32,393,"Seed 8013  •  32-update averages  •  paired logs coincide, so each objective is drawn once",16,"#52687a")
    for i,arm in enumerate(ARMS):
        box(56+i*164,412,20,5,curves[i])
        txt(83+i*164,420,arm,16,curves[i],700)
    for j,(x,start,low,high,ticks) in enumerate([(75,0,0,180,[0,60,120,180]),(575,8,20,50,[20,30,40,50])]):
        width=404
        txt(x,458,"All updates" if not j else "Second half, expanded scale",17,bold=700)
        def xx(i):return x+(i-start)*width/(15-start)
        def yy(v):return 627-(v-low)*148/(high-low)
        for tick in ticks:
            y=yy(tick)
            items.append(f'<path d="M{x} {y:.1f} h{width}" stroke="#dce6ec"/>')
            txt(x-11,round(y+5),tick,14,"#52687a",align="end")
        for i in ([0,3,7,11,15] if not j else [8,10,12,15]):
            txt(round(xx(i)),652,32*(i+1),14,"#52687a",align="middle")
        txt(x+width/2,685,"Last update in each window",15,"#52687a",align="middle")
        for i,a in enumerate(ARMS):
            coords=[]
            for k in range(start,16):
                value=series[a][k]
                assert low <= value <= high
                coords.append(f"{xx(k):.2f},{yy(value):.2f}")
            items.append(f'<polyline points="{" ".join(coords)}" stroke="{curves[i]}" fill="none" stroke-linejoin="round" stroke-width="2.8"/>')
            items.append(f'<circle cx="{xx(15)}" cy="{yy(series[a][-1]):.2f}" r="3.3" fill="{curves[i]}"/>')
    items.extend(["</g>","</svg>"])
    return ("\n".join(items)+"\n").encode()


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export",action="store_true")
    args=ap.parse_args()
    content=render(tables([s for s in STAGES if (OUT/(s+".json")).exists()]))
    if args.export:
        FIGURE.parent.mkdir(exist_ok=True,parents=True)
        FIGURE.write_bytes(content)
    else:
        assert FIGURE.read_bytes()==content
    print("PASS",FIGURE.name)
