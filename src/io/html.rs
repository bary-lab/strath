//! Zero-CDN single-file interactive HTML5 3D/2D Terrain Inspector (`--html`).
//!
//! Embeds base64 PNG layers (Aerial 3D, Satellite, 4-Quadrant Diagnostic, Shaded Heightmap)
//! plus a compact quantized 128×128 metric elevation grid for real-time 60 FPS:
//! - Interactive 3D isometric orbit preview on HTML5 Canvas (drag to orbit/tilt)
//! - Drag-any-line real-meter Elevation & Slope Cross-Section Profiler
//! - Live world-meter `(X, Y, Z, slope°)` hover telemetry & geomorphology audit scorecard

use crate::dsl::TerrainPackage;
use crate::eval::EvalReport;
use crate::field::HeightField;
use crate::io::png::encode_rgb8_png;
use crate::json::escape_json_str;
use crate::render::{AerialConfig, render_aerial, render_diagnostic, render_satellite};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((triple >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(triple & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn render_shaded_heightmap(hf: &HeightField, out_sz: usize) -> Vec<u8> {
    let (lo, hi) = hf.elevation_range();
    let span = (hi - lo).max(1e-3);
    let mut rgb = vec![0u8; out_sz * out_sz * 3];
    let sun = [0.58f32, 0.56, 0.59];
    for py in 0..out_sz {
        let fy = (py as f32 / (out_sz - 1).max(1) as f32) * (hf.height - 1) as f32;
        let gy = (fy.round() as usize).min(hf.height - 1);
        for px in 0..out_sz {
            let fx = (px as f32 / (out_sz - 1).max(1) as f32) * (hf.width - 1) as f32;
            let gx = (fx.round() as usize).min(hf.width - 1);
            let (z, _, _) = hf.sample_height_and_grad(fx, fy);
            let t = ((z - lo) / span).clamp(0.0, 1.0);
            let n = hf.normal_at(gx, gy);
            let shade = (0.35 + 0.65 * (n[0] * sun[0] + n[1] * sun[1] + n[2] * sun[2]).max(0.0))
                .clamp(0.0, 1.0);
            // Hypsometric turbo-inspired studio palette
            let r = (18.0 + 235.0 * t.powf(0.85)) * shade;
            let g = (28.0 + 210.0 * (1.0 - (t - 0.55).abs() * 1.45).clamp(0.0, 1.0) + 45.0 * t)
                * shade;
            let b = (42.0 + 185.0 * (1.0 - t).powf(1.25) + 75.0 * t.powf(2.5)) * shade;
            let o = (py * out_sz + px) * 3;
            rgb[o] = r.clamp(0.0, 255.0) as u8;
            rgb[o + 1] = g.clamp(0.0, 255.0) as u8;
            rgb[o + 2] = b.clamp(0.0, 255.0) as u8;
        }
    }
    rgb
}

fn encode_elevation_grid_u16_b64(hf: &HeightField, grid: usize) -> (String, f32, f32) {
    let (lo, hi) = hf.elevation_range();
    let span = (hi - lo).max(1e-3);
    let mut raw = Vec::with_capacity(grid * grid * 2);
    for y in 0..grid {
        let fy = (y as f32 / (grid - 1).max(1) as f32) * (hf.height - 1) as f32;
        for x in 0..grid {
            let fx = (x as f32 / (grid - 1).max(1) as f32) * (hf.width - 1) as f32;
            let (z, _, _) = hf.sample_height_and_grad(fx, fy);
            let q = (((z - lo) / span).clamp(0.0, 1.0) * 65535.0).round() as u16;
            raw.extend_from_slice(&q.to_le_bytes());
        }
    }
    (encode_base64(&raw), lo, hi)
}

/// Generates a completely self-contained single-file HTML5 3D/2D terrain inspector.
pub fn build_html_inspector(pkg: &TerrainPackage, report: &EvalReport) -> String {
    let aerial_w = 800usize;
    let aerial_h = 450usize;
    let map_sz = 480usize;

    let acfg = AerialConfig::for_theme(pkg.theme, aerial_w, aerial_h);
    let aerial_rgb = render_aerial(&pkg.field, &pkg.biomes, acfg);
    let sat_rgb = render_satellite(
        &pkg.field,
        &pkg.biomes,
        map_sz,
        map_sz,
        acfg.sun_elev_deg + 10.0,
        acfg.sun_azimuth_deg,
    );
    let diag_rgb = render_diagnostic(&pkg.field, map_sz, map_sz);
    let diag_sz = (map_sz / 2) * 2;
    let height_rgb = render_shaded_heightmap(&pkg.field, map_sz);

    let b64_aerial = encode_base64(&encode_rgb8_png(aerial_w, aerial_h, &aerial_rgb));
    let b64_sat = encode_base64(&encode_rgb8_png(map_sz, map_sz, &sat_rgb));
    let b64_diag = encode_base64(&encode_rgb8_png(diag_sz, diag_sz, &diag_rgb));
    let b64_height = encode_base64(&encode_rgb8_png(map_sz, map_sz, &height_rgb));

    let grid_n = 128usize;
    let (b64_elev, elev_lo, elev_hi) = encode_elevation_grid_u16_b64(&pkg.field, grid_n);
    let masks_list: Vec<String> = pkg
        .masks
        .names()
        .iter()
        .map(|n| format!("\"{}\"", escape_json_str(n)))
        .collect();

    let meta_json = format!(
        concat!(
            "{{\"version\":\"{}\",\"theme\":\"{}\",\"res\":[{},{}],\"world_m\":{:.2},\"sea_m\":{:.2},",
            "\"elev_min\":{:.2},\"elev_max\":{:.2},\"grid_n\":{},\"backend\":\"{}\",\"used_gpu\":{},",
            "\"sim_ms\":{:.1},\"score\":{},\"walkable_pct\":{:.1},\"rivers\":{},\"waterfalls\":{},",
            "\"lakes\":{},\"scatter\":{},\"masks\":[{}],\"eval\":{}}}"
        ),
        env!("CARGO_PKG_VERSION"),
        pkg.theme.name(),
        pkg.field.width,
        pkg.field.height,
        pkg.field.scale.world_size_m,
        pkg.field.scale.sea_level_m,
        elev_lo,
        elev_hi,
        grid_n,
        escape_json_str(&pkg.backend_name),
        pkg.used_gpu,
        pkg.total_ms,
        report.score,
        report.walkable_ratio * 100.0,
        pkg.hydrology.rivers.len(),
        pkg.hydrology.waterfalls.len(),
        pkg.hydrology.lake_cell_count,
        pkg.scatter.len(),
        masks_list.join(","),
        report.to_json()
    );

    format!(
        r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>strath {ver} — Interactive Terrain Inspector ({theme})</title>
<style>
:root{{--bg:#0d1117;--panel:#161b22;--border:#30363d;--fg:#e6edf3;--muted:#8b949e;--accent:#58a6ff;--good:#3fb950;--warn:#d29922}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--fg);font:13px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}}
header{{display:flex;align-items:center;justify-content:space-between;padding:10px 18px;border-bottom:1px solid var(--border);background:var(--panel);flex-wrap:wrap;gap:8px}}
.brand{{font-weight:700;font-size:15px;letter-spacing:.3px}}.pill{{background:#21262d;border:1px solid var(--border);border-radius:999px;padding:2px 10px;font-size:12px;color:var(--muted)}}
.pill strong{{color:var(--fg)}}main{{display:grid;grid-template-columns:1fr 310px;gap:14px;padding:14px;max-width:1440px;margin:0 auto}}
@media(max-width:960px){{main{{grid-template-columns:1fr}}}}
.card{{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:12px}}
.tabs{{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px}}
.tabs button{{background:#21262d;color:var(--fg);border:1px solid var(--border);border-radius:6px;padding:6px 12px;cursor:pointer;font-size:12px}}
.tabs button.active{{background:var(--accent);color:#0d1117;border-color:var(--accent);font-weight:600}}
.stage{{position:relative;display:flex;justify-content:center;align-items:center;background:#090c10;border-radius:8px;overflow:hidden;min-height:420px}}
#viewCanvas{{max-width:100%;height:auto;display:block;cursor:crosshair}}
.hint{{color:var(--muted);font-size:12px;margin-top:8px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px}}
#profCanvas{{width:100%;height:170px;background:#090c10;border-radius:8px;display:block;margin-top:8px}}
.kpis{{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:12px}}
.kpi{{background:#0d1117;border:1px solid var(--border);border-radius:8px;padding:8px}}
.kpi .l{{font-size:11px;color:var(--muted)}}.kpi .v{{font-size:16px;font-weight:700;margin-top:2px}}
.bar-row{{display:flex;align-items:center;gap:6px;margin:4px 0;font-size:11px}}.bar-bg{{flex:1;height:7px;background:#21262d;border-radius:4px;overflow:hidden}}.bar-fg{{height:100%;background:var(--accent)}}
h3{{margin:10px 0 6px;font-size:12px;text-transform:uppercase;letter-spacing:.6px;color:var(--muted)}}
.badge-list{{display:flex;flex-wrap:wrap;gap:5px}}.badge{{background:#21262d;border:1px solid var(--border);border-radius:5px;padding:2px 7px;font-size:11px}}
</style>
</head>
<body>
<header>
  <div class="brand">strath v{ver} · Interactive Terrain Inspector</div>
  <div style="display:flex;gap:8px;flex-wrap:wrap">
    <span class="pill">Theme: <strong>{theme}</strong></span>
    <span class="pill">Grid: <strong>{w}×{h}</strong></span>
    <span class="pill">Eval: <strong style="color:var(--good)">{score}/100</strong></span>
    <span class="pill">Zero-CDN Single-File HTML5</span>
  </div>
</header>
<main>
  <div>
    <div class="card">
      <div class="tabs" id="tabs">
        <button data-tab="aerial" class="active">Aerial 3D</button>
        <button data-tab="sat">Satellite Map</button>
        <button data-tab="diag">4-Quad Diagnostic</button>
        <button data-tab="height">Shaded Heightmap</button>
        <button data-tab="orbit">Interactive 3D Orbit</button>
      </div>
      <div class="stage"><canvas id="viewCanvas"></canvas></div>
      <div class="hint">
        <span id="modeHint">Switch to Satellite / Diagnostic / Heightmap and drag any line to profile elevation; drag on 3D Orbit to rotate.</span>
        <span id="cursorInfo">Hover map for metric telemetry</span>
      </div>
    </div>
    <div class="card" style="margin-top:14px">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px">
        <h3 style="margin:0">Elevation Cross-Section Profiler</h3>
        <span id="profStats" style="font-size:12px;color:var(--muted)">Drag across any top-down map tab</span>
      </div>
      <canvas id="profCanvas" width="900" height="170"></canvas>
    </div>
  </div>
  <aside class="card">
    <div class="kpis" id="kpis"></div>
    <h3>Slope Distribution</h3>
    <div id="slopes"></div>
    <h3>Hydrology &amp; Ecology</h3>
    <div id="hydro" style="font-size:12px;color:var(--muted)"></div>
    <h3>Named Masks</h3>
    <div class="badge-list" id="masks"></div>
  </aside>
</main>
<script>
const META = {meta_json};
const IMGS_SRC = {{
  aerial: "data:image/png;base64,{b64_aerial}",
  sat: "data:image/png;base64,{b64_sat}",
  diag: "data:image/png;base64,{b64_diag}",
  height: "data:image/png;base64,{b64_height}"
}};
const ELEV_B64 = "{b64_elev}";
function decodeU16(b64){{
  const bin=atob(b64), u8=new Uint8Array(bin.length);
  for(let i=0;i<bin.length;i++) u8[i]=bin.charCodeAt(i);
  const out=new Float32Array(u8.length>>1), lo=META.elev_min, span=Math.max(1e-3,META.elev_max-lo);
  for(let i=0;i<out.length;i++) out[i]=lo+((u8[i*2]|(u8[i*2+1]<<8))/65535)*span;
  return out;
}}
const ELEV = decodeU16(ELEV_B64);
const N = META.grid_n;
function sampleZ(u,v){{
  const fx=Math.max(0,Math.min(1,u))*(N-1), fy=Math.max(0,Math.min(1,v))*(N-1);
  const x0=Math.floor(fx), y0=Math.floor(fy), x1=Math.min(N-1,x0+1), y1=Math.min(N-1,y0+1);
  const tx=fx-x0, ty=fy-y0;
  return ELEV[y0*N+x0]*(1-tx)*(1-ty)+ELEV[y0*N+x1]*tx*(1-ty)+ELEV[y1*N+x0]*(1-tx)*ty+ELEV[y1*N+x1]*tx*ty;
}}
function sampleSlopeDeg(u,v){{
  const d=1/(N-1), cell=META.world_m/(N-1);
  const dzx=(sampleZ(u+d,v)-sampleZ(u-d,v))/(2*cell), dzy=(sampleZ(u,v+d)-sampleZ(u,v-d))/(2*cell);
  return Math.atan(Math.hypot(dzx,dzy))*180/Math.PI;
}}
const imgs={{}}; let loaded=0;
for(const [k,src] of Object.entries(IMGS_SRC)){{
  const im=new Image(); im.onload=()=>{{if(++loaded===4) renderView();}}; im.src=src; imgs[k]=im;
}}
const vc=document.getElementById("viewCanvas"), vctx=vc.getContext("2d");
const pc=document.getElementById("profCanvas"), pctx=pc.getContext("2d");
let tab="aerial", line={{a:[0.12,0.52],b:[0.88,0.48]}}, dragging=false;
let yaw=0.72, pitch=0.58, lastPtr=null;

function isMapTab(t){{return t==="sat"||t==="diag"||t==="height";}}
function renderView(){{
  if(tab==="orbit"){{ renderOrbit(); return; }}
  const im=imgs[tab]; if(!im||!im.complete) return;
  vc.width=im.naturalWidth; vc.height=im.naturalHeight;
  vctx.drawImage(im,0,0);
  if(isMapTab(tab)){{
    const ax=line.a[0]*vc.width, ay=line.a[1]*vc.height, bx=line.b[0]*vc.width, by=line.b[1]*vc.height;
    vctx.save(); vctx.strokeStyle="#ffcf40"; vctx.lineWidth=2.5; vctx.setLineDash([6,4]);
    vctx.beginPath(); vctx.moveTo(ax,ay); vctx.lineTo(bx,by); vctx.stroke(); vctx.setLineDash([]);
    for(const [pt,lbl] of [[[ax,ay],"A"],[[bx,by],"B"]]){{
      vctx.fillStyle="#ffcf40"; vctx.beginPath(); vctx.arc(pt[0],pt[1],5.5,0,Math.PI*2); vctx.fill();
      vctx.fillStyle="#0d1117"; vctx.font="bold 10px sans-serif"; vctx.textAlign="center"; vctx.fillText(lbl,pt[0],pt[1]+3.5);
    }}
    vctx.restore();
  }}
  renderProfile();
}}
function renderOrbit(){{
  vc.width=800; vc.height=450;
  vctx.fillStyle="#090c10"; vctx.fillRect(0,0,vc.width,vc.height);
  const step=2, lo=META.elev_min, span=Math.max(1,META.elev_max-lo);
  const cy=Math.cos(yaw), sy=Math.sin(yaw), cp=Math.cos(pitch), sp=Math.sin(pitch);
  const scale=260, zScale=0.42;
  const proj=(u,v,z)=>{{
    const x=(u-0.5)*2, y=(v-0.5)*2, h=((z-lo)/span-0.35)*zScale*2;
    const rx=x*cy-y*sy, ry=x*sy+y*cy;
    const pz=ry*cp-h*sp, py=ry*sp+h*cp;
    return [vc.width*0.5+rx*scale, vc.height*0.58+py*scale*0.75-h*scale*0.45, pz];
  }};
  vctx.lineWidth=1;
  for(let y=0;y<N;y+=step){{
    vctx.beginPath();
    for(let x=0;x<N;x+=step){{
      const p=proj(x/(N-1),y/(N-1),ELEV[y*N+x]);
      if(x===0) vctx.moveTo(p[0],p[1]); else vctx.lineTo(p[0],p[1]);
    }}
    const t=y/(N-1); vctx.strokeStyle=`rgba(${{Math.round(80+140*t)}},${{Math.round(165+60*(1-t))}},255,0.55)`; vctx.stroke();
  }}
  for(let x=0;x<N;x+=step*2){{
    vctx.beginPath();
    for(let y=0;y<N;y+=step){{
      const p=proj(x/(N-1),y/(N-1),ELEV[y*N+x]);
      if(y===0) vctx.moveTo(p[0],p[1]); else vctx.lineTo(p[0],p[1]);
    }}
    vctx.strokeStyle="rgba(88,166,255,0.22)"; vctx.stroke();
  }}
}}
function renderProfile(){{
  const W=pc.width, H=pc.height, pad={{l:52,r:18,t:16,b:26}};
  pctx.clearRect(0,0,W,H); pctx.fillStyle="#090c10"; pctx.fillRect(0,0,W,H);
  const samples=180, zs=[], distM=Math.hypot(line.b[0]-line.a[0],line.b[1]-line.a[1])*META.world_m;
  let zMin=1e9, zMax=-1e9, maxGrade=0;
  for(let i=0;i<=samples;i++){{
    const t=i/samples, u=line.a[0]+(line.b[0]-line.a[0])*t, v=line.a[1]+(line.b[1]-line.a[1])*t;
    const z=sampleZ(u,v); zs.push(z); if(z<zMin) zMin=z; if(z>zMax) zMax=z;
  }}
  const ds=Math.max(1e-3,distM/samples);
  for(let i=1;i<=samples;i++) maxGrade=Math.max(maxGrade,Math.abs(zs[i]-zs[i-1])/ds*100);
  const lo=Math.min(zMin,META.sea_m), hi=Math.max(zMax,lo+10), span=hi-lo;
  const xOf=i=>pad.l+(i/samples)*(W-pad.l-pad.r), yOf=z=>pad.t+(1-(z-lo)/span)*(H-pad.t-pad.b);
  pctx.strokeStyle="#21262d"; pctx.lineWidth=1;
  for(let k=0;k<=4;k++){{
    const z=lo+span*k/4, y=yOf(z);
    pctx.beginPath(); pctx.moveTo(pad.l,y); pctx.lineTo(W-pad.r,y); pctx.stroke();
    pctx.fillStyle="#8b949e"; pctx.font="11px monospace"; pctx.fillText(z.toFixed(0)+"m",6,y+4);
  }}
  if(META.sea_m>=lo&&META.sea_m<=hi){{
    const sy=yOf(META.sea_m); pctx.strokeStyle="rgba(56,189,248,0.6)"; pctx.setLineDash([4,4]);
    pctx.beginPath(); pctx.moveTo(pad.l,sy); pctx.lineTo(W-pad.r,sy); pctx.stroke(); pctx.setLineDash([]);
  }}
  pctx.beginPath(); pctx.moveTo(xOf(0),yOf(zs[0]));
  for(let i=1;i<=samples;i++) pctx.lineTo(xOf(i),yOf(zs[i]));
  pctx.lineTo(xOf(samples),H-pad.b); pctx.lineTo(xOf(0),H-pad.b); pctx.closePath();
  const grad=pctx.createLinearGradient(0,pad.t,0,H-pad.b);
  grad.addColorStop(0,"rgba(88,166,255,0.45)"); grad.addColorStop(1,"rgba(88,166,255,0.03)");
  pctx.fillStyle=grad; pctx.fill();
  pctx.beginPath(); pctx.moveTo(xOf(0),yOf(zs[0]));
  for(let i=1;i<=samples;i++) pctx.lineTo(xOf(i),yOf(zs[i]));
  pctx.strokeStyle="#58a6ff"; pctx.lineWidth=2; pctx.stroke();
  pctx.fillStyle="#8b949e"; pctx.font="11px monospace";
  pctx.fillText("A (0m)",pad.l,H-7); pctx.fillText("B ("+distM.toFixed(0)+"m)",W-pad.r-84,H-7);
  document.getElementById("profStats").textContent=`Distance: ${{distM.toFixed(0)}} m · Relief: ${{zMin.toFixed(1)}}m – ${{zMax.toFixed(1)}}m (Δ${{(zMax-zMin).toFixed(1)}}m) · Max Grade: ${{maxGrade.toFixed(1)}}%`;
}}
function ptrUV(ev){{
  const r=vc.getBoundingClientRect();
  return [Math.max(0,Math.min(1,(ev.clientX-r.left)/r.width)), Math.max(0,Math.min(1,(ev.clientY-r.top)/r.height))];
}}
vc.addEventListener("pointerdown",ev=>{{
  dragging=true; lastPtr=[ev.clientX,ev.clientY];
  if(isMapTab(tab)){{ const uv=ptrUV(ev); line.a=uv; line.b=uv; renderView(); }}
}});
window.addEventListener("pointerup",()=>{{dragging=false; lastPtr=null;}});
vc.addEventListener("pointermove",ev=>{{
  if(tab==="orbit"){{
    if(dragging&&lastPtr){{
      yaw+=(ev.clientX-lastPtr[0])*0.008; pitch=Math.max(0.15,Math.min(1.4,pitch+(ev.clientY-lastPtr[1])*0.006));
      lastPtr=[ev.clientX,ev.clientY]; renderOrbit();
    }}
    return;
  }}
  if(isMapTab(tab)){{
    const uv=ptrUV(ev), z=sampleZ(uv[0],uv[1]), sl=sampleSlopeDeg(uv[0],uv[1]);
    document.getElementById("cursorInfo").textContent=`X=${{(uv[0]*META.world_m).toFixed(0)}}m  Y=${{(uv[1]*META.world_m).toFixed(0)}}m  Elev=${{z.toFixed(1)}}m  Slope=${{sl.toFixed(1)}}°`;
    if(dragging){{ line.b=uv; renderView(); }}
  }}
}});
document.getElementById("tabs").addEventListener("click",ev=>{{
  const btn=ev.target.closest("button"); if(!btn) return;
  tab=btn.dataset.tab;
  for(const b of document.querySelectorAll("#tabs button")) b.classList.toggle("active",b===btn);
  renderView();
}});
const kpis=[
  ["Elevation Range",`${{META.elev_min.toFixed(0)}}m .. ${{META.elev_max.toFixed(0)}}m`],
  ["World Extent",`${{(META.world_m/1000).toFixed(2)}} km²`],
  ["Walkable Area",`${{META.walkable_pct.toFixed(1)}}%`],
  ["Sim Time",`${{META.sim_ms.toFixed(0)}} ms`]
];
document.getElementById("kpis").innerHTML=kpis.map(([l,v])=>`<div class="kpi"><div class="l">${{l}}</div><div class="v">${{v}}</div></div>`).join("");
const h=META.eval.slope_histogram_pct||{{}};
const sb=[["Flat 0–15°",h.flat_0_15],["Gentle 15–30°",h.gentle_15_30],["Steep 30–45°",h.steep_30_45],["Cliff 45°+",h.cliff_gt_45]];
document.getElementById("slopes").innerHTML=sb.map(([l,v])=>`<div class="bar-row"><span style="width:86px">${{l}}</span><div class="bar-bg"><div class="bar-fg" style="width:${{Math.min(100,v||0)}}%"></div></div><span style="width:42px;text-align:right">${{(v||0).toFixed(1)}}%</span></div>`).join("");
document.getElementById("hydro").innerHTML=`Backend: <b>${{META.backend}}</b><br>Rivers: <b>${{META.rivers}}</b> · Waterfalls: <b>${{META.waterfalls}}</b> · Lake cells: <b>${{META.lakes}}</b> · Scatter: <b>${{META.scatter}}</b>`;
document.getElementById("masks").innerHTML=META.masks.length?META.masks.map(m=>`<span class="badge">${{m}}</span>`).join(""):'<span style="color:var(--muted);font-size:12px">None defined in pipeline</span>';
renderProfile();
</script>
</body>
</html>
"##,
        ver = env!("CARGO_PKG_VERSION"),
        theme = pkg.theme.name(),
        w = pkg.field.width,
        h = pkg.field.height,
        score = report.score,
        meta_json = meta_json,
        b64_aerial = b64_aerial,
        b64_sat = b64_sat,
        b64_diag = b64_diag,
        b64_height = b64_height,
        b64_elev = b64_elev,
    )
}

/// Writes the zero-CDN interactive HTML5 terrain inspector to `path`.
pub fn write_html_inspector(
    path: &Path,
    pkg: &TerrainPackage,
    report: &EvalReport,
) -> io::Result<()> {
    let html = build_html_inspector(pkg, report);
    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(html.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsl::{execute_pipeline, parse_dsl, preset_dsl};
    use crate::eval::evaluate_terrain;
    use crate::gpu::ComputeBackend;

    #[test]
    fn html_inspector_is_zero_cdn_and_contains_embedded_layers_and_profiler() {
        let dsl = preset_dsl("alpine", 64, Some(7)).unwrap();
        let pipe = parse_dsl(&dsl).unwrap();
        let pkg = execute_pipeline(&pipe, ComputeBackend::Cpu, Some(64)).unwrap();
        let rep = evaluate_terrain(&pkg.field);
        let html = build_html_inspector(&pkg, &rep);
        assert!(html.starts_with("<!DOCTYPE html>"));
        assert!(html.contains("data:image/png;base64,"));
        assert!(html.contains("Elevation Cross-Section Profiler"));
        assert!(!html.contains("https://cdn"), "inspector must be strictly zero-CDN");
        assert!(!html.contains("http://"), "inspector must have no external URLs");
    }
}
