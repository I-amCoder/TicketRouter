"""Build a standalone HTML slideshow (docs/index.html) from presentation/slides/*.html.

    python presentation/build.py
Arrow keys / space / click to navigate, F for fullscreen, N for speaker notes.
"""
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "presentation"
OUT = ROOT / "docs" / "presentation"
FIGS = ROOT / "reports" / "figures"

ARROW = ('<svg viewBox="0 0 36 20" width="36" height="20" aria-hidden="true">'
         '<path d="M0 6h22V0l14 10-14 10v-6H0z" fill="#C2410C"/></svg>')

deck = json.loads((SRC / "deck.json").read_text(encoding="utf-8"))
font_href = next(iter(deck["faces"].values()))["href"]
css = (SRC / "deck.css").read_text(encoding="utf-8")

slides, figures = [], set()
for sid in deck["order"]:
    html = (SRC / "slides" / f"{sid}.html").read_text(encoding="utf-8")
    figures.update(re.findall(r'src="figures/([^"]+)"', html))
    html = re.sub(r'<x-shape kind="arrow-right"[^>]*></x-shape>', ARROW, html)
    slides.append(html)

page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{deck['title']}</title>
<link rel="stylesheet" href="{font_href}">
<style>
html, body {{ margin:0; height:100%; background:#0B1222; overflow:hidden; }}
#stage {{ position:absolute; left:50%; top:50%; width:1920px; height:1080px; transform-origin:0 0; }}
#stage > section {{ position:absolute; inset:0; width:1920px; height:1080px; display:none; overflow:hidden; }}
#stage > section.active {{ display:flex; }}
section > aside {{ display:none; }}
#notes {{ position:fixed; left:0; right:0; bottom:0; max-height:30vh; overflow:auto; background:rgba(11,18,34,.94);
  color:#E5E9F0; font:18px/1.5 Inter, Arial, sans-serif; padding:16px 24px; display:none; }}
#hud {{ position:fixed; right:16px; bottom:12px; color:#8A96AB; font:14px Inter, Arial, sans-serif; }}
.nav {{ position:fixed; top:0; bottom:0; width:15%; cursor:pointer; }}
#prev {{ left:0; }} #next {{ right:0; }}
#home {{ position:fixed; left:16px; top:12px; z-index:5; color:#C9D3E3; font:600 14px Inter, Arial, sans-serif; text-decoration:none;
  background:rgba(11,18,34,.7); padding:6px 12px; border-radius:999px; }}
#home:hover {{ color:#F7F6F2; }}
{css}
</style>
</head>
<body>
<div id="stage">
{chr(10).join(slides)}
</div>
<div class="nav" id="prev" title="Previous"></div><div class="nav" id="next" title="Next"></div>
<a id="home" href="../">← Home</a>
<div id="notes"></div>
<div id="hud"></div>
<script>
const S=[...document.querySelectorAll('#stage > section')], stage=document.getElementById('stage');
const notes=document.getElementById('notes'), hud=document.getElementById('hud');
let i=Math.max(0,Math.min(S.length-1,(parseInt(location.hash.replace('#slide-',''))||1)-1));
function fit(){{const s=Math.min(innerWidth/1920,innerHeight/1080);stage.style.transform=`scale(${{s}}) translate(-50%,-50%)`;}}
function show(n){{i=Math.max(0,Math.min(S.length-1,n));S.forEach((s,k)=>s.classList.toggle('active',k===i));
  const a=S[i].querySelector('aside');notes.textContent=a?a.textContent:'';hud.textContent=`${{i+1}} / ${{S.length}} · ←/→ navigate · F fullscreen · N notes`;
  history.replaceState(null,'','#slide-'+(i+1));}}
addEventListener('resize',fit);
addEventListener('keydown',e=>{{if(['ArrowRight','PageDown',' '].includes(e.key))show(i+1);
  else if(['ArrowLeft','PageUp'].includes(e.key))show(i-1);
  else if(e.key==='Home')show(0);else if(e.key==='End')show(S.length-1);
  else if(e.key==='f'||e.key==='F')document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();
  else if(e.key==='n'||e.key==='N')notes.style.display=notes.style.display==='block'?'none':'block';}});
document.getElementById('prev').onclick=()=>show(i-1);document.getElementById('next').onclick=()=>show(i+1);
fit();show(i);
</script>
</body>
</html>
"""

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(exist_ok=True)
for f in sorted(figures):
    shutil.copy(FIGS / f, OUT / "figures" / f)
(OUT / "index.html").write_text(page, encoding="utf-8")
(OUT.parent / ".nojekyll").write_text("")
print(f"Built {OUT / 'index.html'} with {len(slides)} slides")
