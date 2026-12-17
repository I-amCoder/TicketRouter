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
OUT = ROOT / "docs"
FIGS = ROOT / "reports" / "figures"

# uploaded-asset ids used in the claude.ai deck -> local figure files
BLOBS = {
    "cc714715f5158e7c1aba5cab03b5d693": "01_class_distribution.png",
    "8b10adbcb3b309a8f16ea8afecee6465": "03_model_comparison.png",
    "fc0743176143678d3d9cb6b407cf885a": "04_confusion_matrix.png",
    "b1033f3dec9a67ccc3b8d25dd21ea264": "05_gd_loss_curve.png",
    "0b994ba1bc53af965c3a9869791a4e89": "06_knn_k_curve.png",
    "245497f783fa10759530d16a6d362e2a": "07_tree_depth.png",
}
ARROW = ('<svg viewBox="0 0 36 20" width="36" height="20" aria-hidden="true">'
         '<path d="M0 6h22V0l14 10-14 10v-6H0z" fill="#C2410C"/></svg>')

deck = json.loads((SRC / "deck.json").read_text(encoding="utf-8"))
font_href = next(iter(deck["faces"].values()))["href"]
css = (SRC / "deck.css").read_text(encoding="utf-8")

slides = []
for sid in deck["order"]:
    html = (SRC / "slides" / f"{sid}.html").read_text(encoding="utf-8")
    html = re.sub(r"/_blob/([0-9a-f]{32})", lambda m: "figures/" + BLOBS[m.group(1)], html)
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
{css}
</style>
</head>
<body>
<div id="stage">
{chr(10).join(slides)}
</div>
<div class="nav" id="prev" title="Previous"></div><div class="nav" id="next" title="Next"></div>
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

OUT.mkdir(exist_ok=True)
(OUT / "figures").mkdir(exist_ok=True)
for f in BLOBS.values():
    shutil.copy(FIGS / f, OUT / "figures" / f)
(OUT / "index.html").write_text(page, encoding="utf-8")
(OUT / ".nojekyll").write_text("")
print(f"Built {OUT / 'index.html'} with {len(slides)} slides")
