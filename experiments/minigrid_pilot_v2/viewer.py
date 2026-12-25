"""Convert evaluator traces to a silent, offline HTML player outside Git."""
import argparse
import base64
import json
from pathlib import Path
import struct
import zlib

from .runner import TRACE_LIMIT, external

VIEW_LIMIT = 128 * 1024**2


def png(encoded):
    raw = zlib.decompress(base64.b64decode(encoded))
    if len(raw) != 56 * 56 * 3:
        raise ValueError("invalid RGB frame")

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    scan = b"".join(b"\0" + raw[i:i + 168] for i in range(0, len(raw), 168))
    data = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 56, 56, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(scan)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def render(source, destination):
    source, destination = external(source), external(destination)
    if source.stat().st_size > TRACE_LIMIT:
        raise ValueError("trace exceeds limit")
    episodes = []
    for line in source.read_bytes().splitlines():
        row = json.loads(line)
        steps = row["steps"]
        images = [png(s["observation"]) for s in steps] + [png(steps[-1]["next_observation"])]
        details = [{k: s[k] for k in ("step", "action", "reward", "terminated", "truncated", "action_mode") if k in s}
                   for s in steps]
        episodes.append({"identity": row["identity"], "complete": row["complete"],
                         "images": images, "details": details})
    payload = json.dumps(episodes, separators=(",", ":")).replace("<", "\\u003c")
    html = """<!doctype html><meta charset="utf-8"><title>MiniGrid trace</title>
<style>body{font:16px system-ui;max-width:850px;margin:2em auto}canvas{image-rendering:pixelated;width:336px;height:336px;background:#222}pre{white-space:pre-wrap}</style>
<h1>MiniGrid trace</h1><select id="episodes"></select>
<p><button id="play">Play / pause</button> <button id="prev">Previous</button>
<button id="next">Next</button> <input id="slider" type="range" min="0" value="0"></p>
<canvas id="canvas" width="56" height="56"></canvas><pre id="info"></pre>
<script>const data=PAYLOAD;
const el=id=>document.getElementById(id), select=el('episodes'), slider=el('slider');
let index=0,timer=null,serial=0;
data.forEach((r,i)=>{let o=document.createElement('option');o.value=i;
o.textContent=JSON.stringify(r.identity);select.append(o)});
function draw(){if(!data.length)return;let r=data[+select.value],n=r.images.length;
index=Math.max(0,Math.min(index,n-1));slider.max=n-1;slider.value=index;
let token=++serial,img=new Image();img.onload=()=>{if(token===serial)
el('canvas').getContext('2d').drawImage(img,0,0)};img.src=r.images[index];
el('info').textContent=JSON.stringify({identity:r.identity,complete:r.complete,
frame:index,transition:r.details[index]||'end'},null,2)}
select.onchange=()=>{index=0;draw()};slider.oninput=()=>{index=+slider.value;draw()};
el('prev').onclick=()=>{index--;draw()};el('next').onclick=()=>{index++;draw()};
el('play').onclick=()=>{if(timer){clearInterval(timer);timer=null;return}
timer=setInterval(()=>{if(!data.length||index>=data[+select.value].images.length-1){
clearInterval(timer);timer=null;return}index++;draw()},350)};draw();</script>"""
    output = html.replace("PAYLOAD", payload).encode()
    if len(output) > VIEW_LIMIT:
        raise ValueError("derived viewer exceeds limit")
    with destination.open("xb") as stream:
        stream.write(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("html", type=Path)
    args = parser.parse_args()
    render(args.trace, args.html)


if __name__ == "__main__":
    main()
