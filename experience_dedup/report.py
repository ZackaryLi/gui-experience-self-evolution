from __future__ import annotations

import json
from typing import Any, Dict

from .models import DedupResult


def render_report_html(result: DedupResult, mode: str) -> str:
    report = dict(result.report)
    report["mode"] = mode
    payload: Dict[str, Any] = {
        "report": report,
        "high_confidence_pairs": [
            pair.to_dict(include_records=True)
            for pair in result.high_confidence_pairs
        ],
        "review_pairs": [
            pair.to_dict(include_records=True)
            for pair in result.review_pairs
        ],
        "library_updates": [update.to_dict() for update in result.library_updates],
        "new_records": result.new_records,
    }
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    serialized = (
        serialized.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    return _HTML_TEMPLATE.replace("__REPORT_DATA__", serialized)


_HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>经验去重看板报告</title>
<style>
:root{
  color-scheme:light;
  --bg:#f1f5f9;
  --surface:#ffffff;
  --surface-2:#f8fafc;
  --sidebar:#0f172a;
  --sidebar-hover:#1e293b;
  --sidebar-active:#2563eb;
  --sidebar-text:#cbd5e1;
  --sidebar-muted:#64748b;
  --sidebar-line:#1e293b;
  --text:#0f172a;
  --text-2:#334155;
  --muted:#64748b;
  --subtle:#94a3b8;
  --line:#e2e8f0;
  --line-strong:#cbd5e1;
  --primary:#2563eb;
  --primary-hover:#1d4ed8;
  --primary-soft:#eff6ff;
  --primary-border:#bfdbfe;
  --green:#059669;
  --green-soft:#ecfdf5;
  --green-border:#a7f3d0;
  --orange:#d97706;
  --orange-soft:#fffbeb;
  --orange-border:#fde68a;
  --red:#dc2626;
  --red-soft:#fef2f2;
  --red-border:#fecaca;
  --slate-soft:#f1f5f9;
  --radius:12px;
  --radius-sm:8px;
  --shadow-xs:0 1px 2px rgba(15,23,42,.04);
  --shadow-sm:0 1px 3px rgba(15,23,42,.06),0 1px 2px rgba(15,23,42,.04);
  --shadow-lg:0 20px 50px rgba(15,23,42,.22);
  --sidebar-w:252px;
  --topbar-h:60px;
  --mono:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,"Liberation Mono",monospace;
  --sans:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
}
*{box-sizing:border-box}
html,body{height:100%}
body{
  margin:0;
  background:var(--bg);
  color:var(--text);
  font:13.5px/1.55 var(--sans);
  -webkit-font-smoothing:antialiased;
}
button,input,select{font:inherit}
button{cursor:pointer}
.mono{font-family:var(--mono);font-size:12px}
.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.muted{color:var(--muted)}
.truncate{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}

/* App Shell */
.app{display:flex;min-height:100vh}
.sidebar{
  position:fixed;inset:0 auto 0 0;width:var(--sidebar-w);
  background:var(--sidebar);color:#fff;
  display:flex;flex-direction:column;z-index:40;
  border-right:1px solid var(--sidebar-line);
  transition:transform .22s ease;
}
.brand{
  padding:18px 18px 16px;
  display:flex;align-items:center;gap:11px;
  border-bottom:1px solid var(--sidebar-line);
}
.brand-icon{
  width:34px;height:34px;border-radius:9px;
  background:linear-gradient(135deg,#3b82f6,#1d4ed8);
  display:grid;place-items:center;flex:none;
  box-shadow:0 4px 12px rgba(37,99,235,.35);
}
.brand-title{font-weight:700;font-size:15px;letter-spacing:.2px;line-height:1.2}
.brand-sub{font-size:11px;color:var(--sidebar-muted);margin-top:2px;letter-spacing:.3px}
.nav-section{padding:14px 12px 8px;flex:1;overflow-y:auto}
.nav-label{
  font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.7px;
  color:var(--sidebar-muted);padding:4px 10px 8px;
}
.nav-item{
  width:100%;display:flex;align-items:center;gap:10px;
  padding:9px 11px;margin:2px 0;border:0;border-radius:8px;
  background:transparent;color:var(--sidebar-text);
  text-align:left;font-size:13.5px;font-weight:500;
  transition:background .15s,color .15s;
}
.nav-item svg{width:17px;height:17px;flex:none;opacity:.8}
.nav-item:hover{background:var(--sidebar-hover);color:#fff}
.nav-item.active{background:var(--sidebar-active);color:#fff;box-shadow:0 2px 8px rgba(37,99,235,.35)}
.nav-item.active svg{opacity:1}
.nav-badge{
  margin-left:auto;padding:1px 7px;border-radius:999px;
  font-size:11px;font-weight:600;font-variant-numeric:tabular-nums;
  background:rgba(255,255,255,.1);color:#e2e8f0;
}
.nav-item.active .nav-badge{background:rgba(255,255,255,.22);color:#fff}
.nav-badge.warn{background:rgba(245,158,11,.22);color:#fcd34d}
.nav-badge.green{background:rgba(16,185,129,.22);color:#6ee7b7}
.nav-badge.red{background:rgba(239,68,68,.24);color:#fca5a5}

.sidebar-foot{
  padding:14px 14px 16px;border-top:1px solid var(--sidebar-line);
  background:rgba(2,6,23,.35);
}
.run-card{
  background:rgba(30,41,59,.65);border:1px solid rgba(148,163,184,.14);
  border-radius:10px;padding:11px 12px;font-size:12px;
}
.run-mode{
  display:inline-flex;align-items:center;gap:6px;
  padding:3px 8px;border-radius:6px;font-size:11px;font-weight:700;
  letter-spacing:.3px;margin-bottom:9px;
}
.run-mode .dot{width:7px;height:7px;border-radius:50%}
.run-mode.apply{background:rgba(16,185,129,.18);color:#6ee7b7}
.run-mode.apply .dot{background:#10b981}
.run-mode.report{background:rgba(59,130,246,.2);color:#93c5fd}
.run-mode.report .dot{background:#3b82f6}
.run-meta-list{display:grid;gap:5px;color:#94a3b8}
.run-meta-row{display:flex;justify-content:space-between;gap:8px;align-items:center}
.run-meta-row strong{color:#e2e8f0;font-weight:500;text-align:right;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}

.backdrop{
  display:none;position:fixed;inset:0;background:rgba(15,23,42,.5);z-index:35;
}
.backdrop.open{display:block}

/* Main Workspace */
.main-area{flex:1;margin-left:var(--sidebar-w);min-width:0;display:flex;flex-direction:column}
.topbar{
  position:sticky;top:0;z-index:30;min-height:var(--topbar-h);
  background:rgba(255,255,255,.92);backdrop-filter:blur(10px);
  border-bottom:1px solid var(--line);
  padding:10px 24px;display:flex;align-items:center;justify-content:space-between;gap:14px;
}
.topbar-left{display:flex;align-items:center;gap:12px;min-width:0}
.menu-btn{
  display:none;border:1px solid var(--line);background:#fff;color:var(--text);
  width:34px;height:34px;border-radius:8px;place-items:center;flex:none;
}
.page-title{margin:0;font-size:17px;font-weight:700;letter-spacing:-.1px;line-height:1.25}
.page-sub{margin:1px 0 0;font-size:12px;color:var(--muted)}
.topbar-right{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.status-chip{
  display:inline-flex;align-items:center;gap:6px;padding:5px 10px;
  border-radius:999px;background:var(--surface-2);border:1px solid var(--line);
  font-size:12px;color:var(--text-2);font-variant-numeric:tabular-nums;
}
.segmented{
  display:inline-flex;background:var(--slate-soft);padding:3px;border-radius:8px;
  border:1px solid var(--line);
}
.segmented button{
  border:0;background:transparent;color:var(--muted);padding:4px 10px;
  border-radius:6px;font-size:12px;font-weight:600;transition:all .15s;
}
.segmented button.active{background:#fff;color:var(--text);box-shadow:var(--shadow-xs)}

.content{padding:20px 24px 44px;max-width:1520px;width:100%;margin:0 auto}
.view{display:none;animation:fadeIn .18s ease}
.view.active{display:block}
body.mode-all .view{display:block;margin-bottom:28px}
body.mode-all .view-banner{display:flex}
.view-banner{
  display:none;align-items:center;justify-content:space-between;
  margin:0 0 12px;padding-bottom:8px;border-bottom:2px solid var(--line);
}
.view-banner h2{margin:0;font-size:16px;color:var(--text)}
.view-banner span{font-size:12px;color:var(--muted)}
@keyframes fadeIn{from{opacity:0;transform:translateY(3px)}to{opacity:1;transform:none}}

/* Cards & Bento Grid */
.bento-4{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px}
.bento-12{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:16px;margin-top:16px}
.col-12{grid-column:span 12}
.col-8{grid-column:span 8}
.col-7{grid-column:span 7}
.col-6{grid-column:span 6}
.col-5{grid-column:span 5}
.col-4{grid-column:span 4}

.kpi-card{
  background:var(--surface);border:1px solid var(--line);border-radius:var(--radius);
  padding:16px 18px;box-shadow:var(--shadow-xs);position:relative;overflow:hidden;
  transition:border-color .15s,box-shadow .15s,transform .15s;
}
.kpi-card.clickable{cursor:pointer}
.kpi-card.clickable:hover{border-color:var(--primary-border);box-shadow:var(--shadow-sm);transform:translateY(-1px)}
.kpi-card::before{content:"";position:absolute;inset:0 auto 0 0;width:4px;background:var(--line-strong)}
.kpi-card.blue::before{background:var(--primary)}
.kpi-card.green::before{background:var(--green)}
.kpi-card.orange::before{background:var(--orange)}
.kpi-card.slate::before{background:#475467}
.kpi-top{display:flex;justify-content:space-between;align-items:center;gap:8px}
.kpi-label{font-size:12px;font-weight:600;color:var(--muted)}
.kpi-tag{
  font-size:11px;font-weight:600;padding:2px 7px;border-radius:999px;
  background:var(--slate-soft);color:var(--text-2);font-variant-numeric:tabular-nums;
}
.kpi-tag.blue{background:var(--primary-soft);color:var(--primary)}
.kpi-tag.green{background:var(--green-soft);color:var(--green)}
.kpi-tag.orange{background:var(--orange-soft);color:var(--orange)}
.kpi-value{
  font-size:28px;font-weight:800;letter-spacing:-.5px;
  margin:8px 0 4px;line-height:1.1;font-variant-numeric:tabular-nums;
}
.kpi-sub{font-size:12px;color:var(--muted);display:flex;align-items:center;justify-content:space-between;gap:8px}
.mini-progress{height:5px;border-radius:999px;background:#e2e8f0;margin-top:10px;overflow:hidden}
.mini-progress i{display:block;height:100%;border-radius:999px;background:var(--primary)}
.mini-progress.green i{background:var(--green)}
.mini-progress.orange i{background:var(--orange)}

.sub-kpi-strip{
  display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-top:12px;
}
.sub-kpi{
  background:var(--surface);border:1px solid var(--line);border-radius:10px;
  padding:11px 14px;display:flex;align-items:center;justify-content:space-between;gap:10px;
  box-shadow:var(--shadow-xs);
}
.sub-kpi.clickable{cursor:pointer;transition:border-color .15s,background .15s}
.sub-kpi.clickable:hover{border-color:var(--primary-border);background:#fafcff}
.sub-kpi span{font-size:12px;color:var(--muted)}
.sub-kpi strong{font-size:18px;font-weight:700;font-variant-numeric:tabular-nums}

.panel{
  background:var(--surface);border:1px solid var(--line);border-radius:var(--radius);
  box-shadow:var(--shadow-xs);display:flex;flex-direction:column;min-width:0;
}
.panel-head{
  padding:14px 18px;border-bottom:1px solid var(--line);
  display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;
}
.panel-head h3{margin:0;font-size:14.5px;font-weight:700;color:var(--text)}
.panel-head p{margin:2px 0 0;font-size:12px;color:var(--muted)}
.panel-body{padding:16px 18px;flex:1;min-width:0}

/* Funnel */
.funnel-list{display:grid;gap:13px}
.funnel-step{
  display:grid;grid-template-columns:150px 1fr 98px;align-items:center;gap:12px;
}
.funnel-step-label{font-size:12.5px;font-weight:600;color:var(--text-2)}
.funnel-step-sub{display:block;font-size:11px;font-weight:400;color:var(--muted)}
.funnel-track{
  height:28px;background:var(--surface-2);border:1px solid var(--line);
  border-radius:8px;overflow:hidden;position:relative;display:flex;align-items:center;
}
.funnel-fill{
  height:100%;border-radius:7px;transition:width .4s ease;min-width:4px;
  display:flex;align-items:center;padding:0 10px;color:#fff;font-size:11.5px;font-weight:700;
  white-space:nowrap;
}
.funnel-fill.s1{background:linear-gradient(90deg,#334155,#475569)}
.funnel-fill.s2{background:linear-gradient(90deg,#2563eb,#3b82f6)}
.funnel-fill.s3{background:linear-gradient(90deg,#d97706,#f59e0b)}
.funnel-fill.s4{background:linear-gradient(90deg,#059669,#10b981)}
.funnel-val{text-align:right;font-variant-numeric:tabular-nums}
.funnel-val strong{display:block;font-size:15px;line-height:1.2}
.funnel-val span{font-size:11px;color:var(--muted)}

/* Donut & Efficiency */
.donut-wrap{display:flex;align-items:center;gap:18px;flex-wrap:wrap}
.donut-box{position:relative;width:124px;height:124px;flex:none}
.donut-center{
  position:absolute;inset:0;display:flex;flex-direction:column;
  align-items:center;justify-content:center;text-align:center;
}
.donut-center strong{font-size:20px;font-weight:800;line-height:1.1;font-variant-numeric:tabular-nums}
.donut-center span{font-size:11px;color:var(--muted);margin-top:2px}
.eff-grid{
  flex:1;min-width:180px;display:grid;grid-template-columns:1fr 1fr;gap:10px;
}
.eff-item{
  background:var(--surface-2);border:1px solid var(--line);border-radius:9px;padding:10px 12px;
}
.eff-item span{display:block;font-size:11.5px;color:var(--muted)}
.eff-item strong{display:block;font-size:17px;margin-top:3px;font-variant-numeric:tabular-nums}

/* Stacked Bars & Legend */
.legend{display:flex;gap:14px;flex-wrap:wrap;margin-bottom:12px;font-size:12px;color:var(--text-2)}
.legend-item{display:inline-flex;align-items:center;gap:6px}
.legend-dot{width:9px;height:9px;border-radius:3px}
.stack-group{margin-bottom:14px}
.stack-head{display:flex;justify-content:space-between;font-size:12.5px;margin-bottom:5px}
.stack-bar{
  height:12px;border-radius:999px;overflow:hidden;background:var(--slate-soft);
  display:flex;gap:1px;
}
.stack-seg{height:100%;min-width:2px}
.c-dup{background:#10b981}
.c-rev{background:#f59e0b}
.c-dis{background:#94a3b8}
.c-ins{background:#ef4444}

/* Reason Bars */
.reason-bars{display:grid;gap:10px}
.reason-row{display:grid;gap:4px}
.reason-row-head{display:flex;justify-content:space-between;gap:8px;font-size:12.5px}
.reason-bar-track{height:7px;background:var(--slate-soft);border-radius:999px;overflow:hidden}
.reason-bar-fill{height:100%;background:var(--orange);border-radius:999px}
.health-banner{
  margin-top:16px;padding:10px 12px;border-radius:9px;
  display:flex;align-items:center;justify-content:space-between;gap:10px;
  font-size:12.5px;border:1px solid var(--line);background:var(--surface-2);
}
.health-banner.ok{background:var(--green-soft);border-color:var(--green-border);color:#065f46}
.health-banner.warn{background:var(--orange-soft);border-color:var(--orange-border);color:#92400e}

/* Badges & Buttons */
.badge{
  display:inline-flex;align-items:center;gap:4px;
  padding:2px 8px;border-radius:999px;font-size:11.5px;font-weight:600;
  background:var(--slate-soft);color:var(--text-2);white-space:nowrap;
  border:1px solid transparent;
}
.badge.green{background:var(--green-soft);color:var(--green);border-color:var(--green-border)}
.badge.orange{background:var(--orange-soft);color:var(--orange);border-color:var(--orange-border)}
.badge.red{background:var(--red-soft);color:var(--red);border-color:var(--red-border)}
.badge.blue{background:var(--primary-soft);color:var(--primary);border-color:var(--primary-border)}
.badge.mono{font-family:var(--mono);font-weight:500}

.btn{
  display:inline-flex;align-items:center;justify-content:center;gap:6px;
  border:1px solid var(--line-strong);background:#fff;color:var(--text-2);
  padding:6px 11px;border-radius:8px;font-size:12.5px;font-weight:600;
  transition:all .15s;white-space:nowrap;
}
.btn:hover{border-color:var(--primary);color:var(--primary);background:var(--primary-soft)}
.btn:disabled{opacity:.45;cursor:not-allowed;pointer-events:none}
.btn.primary{background:var(--primary);border-color:var(--primary);color:#fff}
.btn.primary:hover{background:var(--primary-hover);border-color:var(--primary-hover);color:#fff}
.btn.sm{padding:4px 9px;font-size:12px}

/* Tables */
.table-wrap{overflow:auto;border:1px solid var(--line);border-radius:10px;background:#fff}
table{border-collapse:collapse;width:100%;font-size:12.5px}
th,td{text-align:left;padding:9px 12px;border-bottom:1px solid var(--line);vertical-align:middle}
th{
  background:var(--surface-2);color:var(--muted);font-weight:600;
  font-size:11.5px;text-transform:uppercase;letter-spacing:.3px;white-space:nowrap;
}
tr:last-child td{border-bottom:0}
tbody tr:hover{background:#f8fafc}
.score-cell{display:inline-flex;flex-direction:column;align-items:flex-end;min-width:58px}
.score-bar{width:54px;height:4px;border-radius:999px;background:#e2e8f0;margin-top:3px;overflow:hidden}
.score-bar i{display:block;height:100%;border-radius:999px;background:var(--primary)}
.score-bar.high i{background:var(--green)}
.score-bar.mid i{background:var(--orange)}
.pair-cell{max-width:360px}
.pair-cell .ids{font-family:var(--mono);font-size:12px;font-weight:600;color:var(--text)}
.pair-cell .tasks{
  font-size:12px;color:var(--muted);margin-top:2px;
  display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;
}
.reason-tags{display:flex;flex-wrap:wrap;gap:4px;max-width:290px}
.reason-tags .badge{white-space:normal;line-height:1.3}

/* Filters & Toolbars */
.filter-bar{
  display:flex;flex-wrap:wrap;gap:10px;align-items:center;
  padding:14px 16px;background:var(--surface);border:1px solid var(--line);
  border-radius:var(--radius);margin-bottom:14px;box-shadow:var(--shadow-xs);
}
.filter-bar input,.filter-bar select{
  padding:7px 11px;border:1px solid var(--line-strong);border-radius:8px;
  background:#fff;color:var(--text);font-size:13px;min-height:36px;
}
.filter-bar input[type="search"]{flex:1;min-width:220px}
.filter-bar input:focus,.filter-bar select:focus{
  outline:none;border-color:var(--primary);box-shadow:0 0 0 3px rgba(37,99,235,.14);
}
.pill-tabs{display:inline-flex;gap:4px;background:var(--slate-soft);padding:3px;border-radius:8px}
.pill-tab{
  border:0;background:transparent;color:var(--muted);padding:4px 10px;
  border-radius:6px;font-size:12px;font-weight:600;
}
.pill-tab.active{background:#fff;color:var(--text);box-shadow:var(--shadow-xs)}
.toolbar{
  display:flex;justify-content:space-between;align-items:center;
  gap:10px;margin:0 0 10px;font-size:12.5px;color:var(--muted);flex-wrap:wrap;
}

/* Accordion Groups */
.group{
  background:var(--surface);border:1px solid var(--line);border-radius:var(--radius);
  margin-bottom:12px;overflow:hidden;box-shadow:var(--shadow-xs);
}
.group summary{
  cursor:pointer;padding:13px 16px;background:var(--surface);
  list-style:none;display:flex;align-items:center;justify-content:space-between;gap:12px;
}
.group summary::-webkit-details-marker{display:none}
.group summary:hover{background:var(--surface-2)}
.group[open] summary{border-bottom:1px solid var(--line);background:var(--surface-2)}
.group-head-left{display:flex;align-items:center;gap:10px;min-width:0;flex:1}
.chev{width:16px;height:16px;color:var(--muted);transition:transform .18s;flex:none}
.group[open] .chev{transform:rotate(90deg);color:var(--primary)}
.group-head-right{display:flex;align-items:center;gap:6px;flex-wrap:wrap;flex:none}
.group-body{padding:15px 16px}
.lineage-strip{
  display:flex;align-items:center;gap:6px;flex-wrap:wrap;
  padding:9px 12px;border-radius:8px;background:var(--surface-2);
  border:1px solid var(--line);margin-bottom:12px;font-size:12px;
}
.lineage-label{color:var(--muted);font-weight:600;margin-right:4px}

/* Diff Panels */
.diff-grid{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:10px 0 14px}
.diff-box{border:1px solid var(--line);border-radius:10px;overflow:hidden;background:#fff}
.diff-box-head{
  padding:8px 12px;background:var(--surface-2);border-bottom:1px solid var(--line);
  font-size:12px;font-weight:700;color:var(--text-2);
  display:flex;justify-content:space-between;align-items:center;
}
.instruction-list{list-style:none;padding:8px;margin:0;display:grid;gap:5px}
.instruction-list li{
  padding:7px 10px;border-radius:7px;font-size:12.5px;
  background:var(--surface-2);border:1px solid transparent;
  overflow-wrap:anywhere;display:flex;align-items:flex-start;gap:7px;
}
.inst-mark{
  font-family:var(--mono);font-weight:700;font-size:12px;flex:none;
  width:15px;text-align:center;line-height:1.5;
}
.instruction-list li.added,.instruction-list li.common{
  background:var(--green-soft);border-color:var(--green-border);color:#065f46;
}
.instruction-list li.unique{
  background:var(--orange-soft);border-color:var(--orange-border);color:#92400e;
}

/* KV & Config */
.kv{display:grid;grid-template-columns:minmax(130px,auto) 1fr;gap:8px 16px;margin:0}
.kv dt{color:var(--muted);font-size:12.5px}
.kv dd{margin:0;color:var(--text);font-weight:500;overflow-wrap:anywhere;font-size:12.5px}
.bucket-grid{display:flex;flex-wrap:wrap;gap:8px}
.bucket-chip{
  padding:6px 10px;border-radius:8px;background:var(--surface-2);
  border:1px solid var(--line);font-size:12px;display:inline-flex;gap:8px;align-items:center;
}
.bucket-chip strong{font-variant-numeric:tabular-nums;color:var(--primary)}
pre.code-block{
  margin:0;white-space:pre-wrap;overflow-wrap:anywhere;
  background:#0f172a;color:#e2e8f0;padding:14px 16px;border-radius:10px;
  max-height:420px;overflow:auto;font:12px/1.6 var(--mono);
}

/* Empty State */
.empty{
  padding:34px 20px;text-align:center;color:var(--muted);
  border:1px dashed var(--line-strong);border-radius:10px;background:var(--surface-2);
  font-size:13px;
}

/* Comparison Modal */
dialog{
  width:min(1240px,95vw);max-height:92vh;border:1px solid var(--line);
  border-radius:14px;padding:0;box-shadow:var(--shadow-lg);
  background:var(--bg);color:var(--text);overflow:hidden;
}
dialog::backdrop{background:rgba(15,23,42,.58);backdrop-filter:blur(2px)}
.dialog-shell{display:flex;flex-direction:column;max-height:92vh}
.dialog-head{
  display:flex;justify-content:space-between;align-items:center;gap:14px;
  padding:14px 20px;border-bottom:1px solid var(--line);background:#fff;flex:none;
}
.dialog-title-wrap{display:flex;align-items:center;gap:10px;min-width:0}
.dialog-title-wrap h3{margin:0;font-size:15px;font-family:var(--mono);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.dialog-actions{display:flex;align-items:center;gap:6px;flex:none}
.dialog-body{padding:18px 20px 22px;overflow-y:auto;flex:1}
.pair-summary{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:12px}
.lineage-bar{
  display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-bottom:14px;
}
.lineage-node{
  background:#fff;border:1px solid var(--line);border-radius:9px;padding:9px 12px;
}
.lineage-node span{display:block;font-size:11px;color:var(--muted)}
.lineage-node strong{display:block;font-family:var(--mono);font-size:12.5px;margin-top:2px;overflow-wrap:anywhere}
.score-grid{
  display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin-bottom:14px;
}
.score-card{
  padding:10px 12px;border:1px solid var(--line);border-radius:9px;background:#fff;
}
.score-card-top{display:flex;justify-content:space-between;align-items:baseline;gap:6px}
.score-card span{color:var(--muted);font-size:11.5px;font-weight:600}
.score-card strong{font-size:16px;font-variant-numeric:tabular-nums}
.compare{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:12px}
.record-card{
  border:1px solid var(--line);border-radius:11px;background:#fff;
  display:flex;flex-direction:column;min-width:0;overflow:hidden;
}
.record-head{
  padding:11px 14px;background:var(--surface-2);border-bottom:1px solid var(--line);
  display:flex;align-items:center;justify-content:space-between;gap:8px;
}
.record-head h4{margin:0;font-size:13.5px;font-weight:700}
.record-body{padding:14px;display:grid;gap:14px}
.record-section-title{
  font-size:11.5px;font-weight:700;text-transform:uppercase;letter-spacing:.4px;
  color:var(--muted);margin:0 0 7px;display:flex;justify-content:space-between;align-items:center;
}
.record-content{
  margin:0;white-space:pre-wrap;overflow-wrap:anywhere;
  font:12px/1.6 var(--mono);background:var(--surface-2);color:var(--text-2);
  border:1px solid var(--line);border-radius:8px;padding:11px 12px;max-height:260px;overflow:auto;
}

.footer{
  text-align:center;color:var(--subtle);font-size:12px;
  margin-top:26px;padding-top:14px;border-top:1px solid var(--line);
}

/* Responsive */
@media(max-width:1180px){
  .bento-4,.sub-kpi-strip{grid-template-columns:repeat(2,minmax(0,1fr))}
  .col-8,.col-7,.col-6,.col-5,.col-4{grid-column:span 12}
}
@media(max-width:900px){
  .sidebar{transform:translateX(-100%)}
  .sidebar.open{transform:translateX(0)}
  .main-area{margin-left:0}
  .menu-btn{display:grid}
  .topbar{padding:10px 14px}
  .content{padding:14px 14px 36px}
  .compare,.diff-grid,.lineage-bar{grid-template-columns:1fr}
  .score-grid{grid-template-columns:repeat(2,minmax(0,1fr))}
}
@media(max-width:600px){
  .bento-4,.sub-kpi-strip{grid-template-columns:1fr}
  .funnel-step{grid-template-columns:1fr;gap:5px}
  .funnel-val{text-align:left;display:flex;align-items:baseline;gap:8px}
  .status-chip{display:none}
}
@media print{
  .sidebar,.topbar,.backdrop,.filter-bar,.btn{display:none!important}
  .main-area{margin-left:0!important}
  .view{display:block!important;margin-bottom:24px;page-break-inside:avoid}
  .view-banner{display:flex!important}
  body{background:#fff}
  .panel,.kpi-card,.group{box-shadow:none!important}
}
</style>
</head>
<body>
<div class="app">
  <aside class="sidebar" id="sidebar">
    <div class="brand">
      <div class="brand-icon" aria-hidden="true">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/></svg>
      </div>
      <div>
        <div class="brand-title">经验去重看板</div>
        <div class="brand-sub">DEDUP AUDIT DASHBOARD</div>
      </div>
    </div>
    <nav class="nav-section" id="side-nav" aria-label="看板导航">
      <div class="nav-label">工作区视图</div>
      <button class="nav-item active" data-view="overview" type="button">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 13h8V3H3zM13 21h8v-6h-8zM13 3h8v8h-8zM3 21h8v-4H3z"/></svg>
        <span>总览看板</span>
      </button>
      <button class="nav-item" data-view="duplicates" type="button">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01"/></svg>
        <span>高置信合并</span>
        <span class="nav-badge" id="badge-duplicates">0</span>
      </button>
      <button class="nav-item" data-view="review" type="button">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>
        <span>人工复核台</span>
        <span class="nav-badge warn" id="badge-review">0</span>
      </button>
      <button class="nav-item" data-view="library" type="button">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 3v18M3 12h18"/><rect x="3" y="3" width="18" height="18" rx="3"/></svg>
        <span>跨库只读检查</span>
        <span class="nav-badge green" id="badge-library">0</span>
      </button>
      <button class="nav-item" data-view="quality" type="button">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>
        <span>质量与参数</span>
        <span class="nav-badge" id="badge-quality">OK</span>
      </button>
    </nav>
    <div class="sidebar-foot">
      <div class="run-card">
        <div class="run-mode" id="side-mode"><span class="dot"></span><span></span></div>
        <div class="run-meta-list" id="side-meta"></div>
      </div>
    </div>
  </aside>
  <div class="backdrop" id="backdrop"></div>

  <div class="main-area">
    <header class="topbar">
      <div class="topbar-left">
        <button class="menu-btn" id="menu-btn" type="button" aria-label="打开导航">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 12h18M3 6h18M3 18h18"/></svg>
        </button>
        <div style="min-width:0">
          <h1 class="page-title" id="topbar-title">去重总览看板</h1>
          <p class="page-sub" id="topbar-desc">输入规模、转化漏斗、判定分布与待复核工作量</p>
        </div>
      </div>
      <div class="topbar-right">
        <div class="status-chip" id="topbar-chip"></div>
        <div class="segmented" role="group" aria-label="布局模式">
          <button type="button" id="mode-tabs" class="active">分栏看板</button>
          <button type="button" id="mode-all">全览平铺</button>
        </div>
        <button type="button" class="btn sm" id="print-btn">打印报告</button>
      </div>
    </header>

    <main class="content">
      <!-- VIEW 1: OVERVIEW -->
      <section class="view active" id="view-overview">
        <div class="view-banner"><h2>去重总览看板</h2><span>核心 KPI、转化漏斗与计算效率</span></div>
        <div class="bento-4" id="hero-kpis"></div>
        <div class="sub-kpi-strip" id="sub-kpis"></div>

        <div class="bento-12">
          <div class="panel col-12">
            <div class="panel-head">
              <div>
                <h3>入库相似度分布与动态阈值</h3>
                <p>全部有效候选经验对的 S_final 核密度曲线、双峰低谷与本次实际生效阈值</p>
              </div>
            </div>
            <div class="panel-body">
              <div class="pair-summary" id="threshold-summary"></div>
              <svg id="threshold-chart" viewBox="0 0 1000 340" role="img" aria-label="S_final 相似度分布与动态阈值" style="display:block;width:100%;height:auto;min-height:280px"></svg>
              <div class="muted" id="threshold-details"></div>
            </div>
          </div>

          <div class="panel col-7">
            <div class="panel-head">
              <div>
                <h3>去重处理转化漏斗</h3>
                <p>追踪新经验从输入到内部合并、跨库收敛及最终净新增的流转比例</p>
              </div>
              <span class="badge blue" id="funnel-rate-badge"></span>
            </div>
            <div class="panel-body">
              <div class="funnel-list" id="funnel"></div>
            </div>
          </div>

          <div class="panel col-5">
            <div class="panel-head">
              <div>
                <h3>候选生成与计算规模</h3>
                <p>动态阈值需要完整分布，入库低相似候选同样参与 S_final 计算</p>
              </div>
            </div>
            <div class="panel-body">
              <div class="donut-wrap">
                <div class="donut-box" id="prune-donut"></div>
                <div class="eff-grid" id="candidate-stats"></div>
              </div>
            </div>
          </div>

          <div class="panel col-7">
            <div class="panel-head">
              <div>
                <h3>候选关系判定分布</h3>
                <p>按「批内去重」与「入库去重」拆分的四类判定统计</p>
              </div>
            </div>
            <div class="panel-body">
              <div class="legend">
                <span class="legend-item"><i class="legend-dot c-dup"></i>高置信重复</span>
                <span class="legend-item"><i class="legend-dot c-rev"></i>疑似重复</span>
                <span class="legend-item"><i class="legend-dot c-dis"></i>不重复</span>
                <span class="legend-item"><i class="legend-dot c-ins"></i>证据不足</span>
              </div>
              <div id="decision-stacks"></div>
              <div class="table-wrap" style="margin-top:14px">
                <table>
                  <thead><tr><th>候选关系</th><th>判定结果</th><th class="num">占比</th><th class="num">数量</th></tr></thead>
                  <tbody id="decision-rows"></tbody>
                </table>
              </div>
            </div>
          </div>

          <div class="panel col-5">
            <div class="panel-head">
              <div>
                <h3>复核原因分布与数据健康</h3>
                <p>快速定位进入人工复核的主要规则触发源</p>
              </div>
              <button type="button" class="btn sm" id="jump-review-btn">进入复核台</button>
            </div>
            <div class="panel-body">
              <div id="review-reason-chart"></div>
              <div id="health-banner-slot"></div>
            </div>
          </div>
        </div>
      </section>

      <!-- VIEW 2: HIGH CONFIDENCE DUPLICATES -->
      <section class="view" id="view-duplicates">
        <div class="view-banner"><h2>高置信重复与合并血缘</h2><span>按最终幸存经验分组审计</span></div>
        <div class="filter-bar">
          <input id="dup-search" type="search" placeholder="搜索幸存 ID、关联经验 ID 或 task 文本...">
          <select id="dup-relation">
            <option value="">全部候选关系</option>
            <option value="within_new">批内去重</option>
            <option value="new_to_library">入库去重</option>
          </select>
          <button type="button" class="btn sm" id="dup-expand-all">全部展开</button>
          <button type="button" class="btn sm" id="dup-collapse-all">全部折叠</button>
        </div>
        <div class="toolbar">
          <span id="dup-count"></span>
          <span>点击任意经验对的「查看对比」可审阅完整左右记录与评分明细</span>
        </div>
        <div id="duplicate-groups"></div>
      </section>

      <!-- VIEW 3: REVIEW WORKBENCH -->
      <section class="view" id="view-review">
        <div class="view-banner"><h2>人工复核工作台</h2><span>批内去重审计采用方，入库去重复核疑似与证据不足记录</span></div>
        <div class="filter-bar">
          <input id="review-search" type="search" placeholder="搜索经验 ID、task 或来源引用...">
          <div class="pill-tabs" id="review-rel-tabs" role="tablist">
            <button type="button" class="pill-tab active" data-rel="">全部关系</button>
            <button type="button" class="pill-tab" data-rel="within_new">批内去重</button>
            <button type="button" class="pill-tab" data-rel="new_to_library">入库去重</button>
          </div>
          <select id="review-app"><option value="">全部 App 范围</option></select>
          <select id="review-reason"><option value="">全部判定原因</option></select>
          <select id="review-sort">
            <option value="final">按 S_final 降序</option>
            <option value="task">按 S_task 降序</option>
            <option value="inst">按 S_inst 降序</option>
            <option value="id">按经验 ID 排序</option>
          </select>
          <button type="button" class="btn sm" id="review-reset">重置</button>
        </div>
        <div class="toolbar">
          <span id="review-count"></span>
          <span>在对比弹窗中支持键盘 ← / → 快速切换上一条 / 下一条</span>
        </div>
        <div id="review-table"></div>
      </section>

      <!-- VIEW 4: LIBRARY DIFF -->
      <section class="view" id="view-library">
        <div class="view-banner"><h2>跨库只读检查</h2><span>跨库只标注重复并排除新增，不合并、不修改、不取舍库内经验</span></div>
        <div class="filter-bar">
          <input id="lib-search" type="search" placeholder="搜索库内经验 ID、来源新经验 ID 或新增指令内容...">
          <button type="button" class="btn sm" id="lib-expand-all">全部展开</button>
          <button type="button" class="btn sm" id="lib-collapse-all">全部折叠</button>
        </div>
        <div class="toolbar">
          <span id="lib-count"></span>
          <span>绿色 + 标记为本次合并新增的 instructions</span>
        </div>
        <div id="library-updates"></div>
      </section>

      <!-- VIEW 5: QUALITY & CONFIG -->
      <section class="view" id="view-quality">
        <div class="view-banner"><h2>数据质量与运行参数</h2><span>缺失字段排查与本次运行完整配置快照</span></div>
        <div class="bento-12" style="margin-top:0">
          <div class="panel col-6">
            <div class="panel-head">
              <div>
                <h3>数据质量体检</h3>
                <p>统计输入经验中缺失或异常字段分布</p>
              </div>
            </div>
            <div class="panel-body" id="data-issues"></div>
          </div>

          <div class="panel col-6">
            <div class="panel-head">
              <div>
                <h3>运行环境与元数据</h3>
                <p>本次去重任务的模式、耗时、模型及版本参数</p>
              </div>
            </div>
            <div class="panel-body">
              <dl class="kv" id="run-info"></dl>
            </div>
          </div>

          <div class="panel col-12" id="bucket-panel">
            <div class="panel-head">
              <div>
                <h3>分桶规模统计 (Bucket Sizes)</h3>
                <p>各 App / 作用域候选分桶的经验分布情况</p>
              </div>
            </div>
            <div class="panel-body" id="bucket-stats"></div>
          </div>

          <div class="panel col-12">
            <div class="panel-head">
              <div>
                <h3>完整配置与分桶 JSON 快照</h3>
                <p>与本次离线 JSON 报告对应的完整配置参数</p>
              </div>
              <button type="button" class="btn sm" id="copy-config-btn">复制 JSON</button>
            </div>
            <div class="panel-body">
              <pre class="code-block" id="config-json"></pre>
            </div>
          </div>
        </div>
      </section>

      <div class="footer">自包含离线审计看板 · 数据与本次 JSON 去重报告完全一致</div>
    </main>
  </div>
</div>

<dialog id="pair-dialog">
  <div class="dialog-shell">
    <div class="dialog-head">
      <div class="dialog-title-wrap">
        <h3 id="dialog-title"></h3>
        <span class="badge blue" id="dialog-pos" style="display:none"></span>
      </div>
      <div class="dialog-actions">
        <button type="button" class="btn sm" id="dialog-prev">← 上一条</button>
        <button type="button" class="btn sm" id="dialog-next">下一条 →</button>
        <button type="button" class="btn sm" id="dialog-close">关闭</button>
      </div>
    </div>
    <div class="dialog-body" id="dialog-body"></div>
  </div>
</dialog>

<script id="report-data" type="application/json">__REPORT_DATA__</script>
<script>
"use strict";
const data = JSON.parse(document.getElementById("report-data").textContent);
const report = data.report || {};
const input = report.input || {};
const output = report.output || {};
const scoring = report.scoring || {};
const thresholdAnalysis = report.threshold_analysis || {};
const high = (data.high_confidence_pairs || []).map((p, i) => ({ ...p, _key: "high-" + i }));
const reviews = (data.review_pairs || []).map((p, i) => ({ ...p, _key: "review-" + i }));
const libraryUpdates = data.library_updates || [];
const newRecords = data.new_records || [];
const reviewItems = [...high.filter(p => p.relation === "within_new"), ...reviews];
const pairs = [...high, ...reviews];
const pairByKey = new Map(pairs.map(p => [p._key, p]));

const $ = id => document.getElementById(id);
function node(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined && text !== null) n.textContent = String(text);
  return n;
}
function fmt(value, digits = 6) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  return Number(value).toFixed(digits).replace(/\.?0+$/, "");
}
function pct(part, total, digits = 1) {
  const t = Number(total || 0);
  if (!t) return "0%";
  return ((Number(part || 0) / t) * 100).toFixed(digits).replace(/\.0+$/, "") + "%";
}
function integer(value) {
  return Number(value || 0).toLocaleString("zh-CN");
}
function badge(text, kind = "") {
  return node("span", kind ? "badge " + kind : "badge", text);
}
function recordId(record) {
  if (!record) return "—";
  return record._id || record.task_id || "—";
}
function taskOf(record) {
  return record && record.task ? record.task : "（空 task）";
}
function appOf(record) {
  if (!record) return "—";
  const apps = Array.isArray(record.app_name) ? record.app_name : [record.app_name];
  const bundles = Array.isArray(record.bundle_name) ? record.bundle_name : [record.bundle_name];
  return [...apps, ...bundles].filter(Boolean).join(" / ") || "—";
}
function instructionsOf(record) {
  return record && Array.isArray(record.instructions) ? record.instructions : [];
}
function norm(value) {
  return String(value ?? "").normalize("NFKC").trim().toLocaleLowerCase().replace(/\s+/g, " ");
}
function empty(text) {
  return node("div", "empty", text);
}
function scoreBarNode(val, digits = 4) {
  const wrap = node("div", "score-cell");
  wrap.appendChild(node("span", "", fmt(val, digits)));
  const n = Number(val);
  const ratio = Number.isFinite(n) ? Math.max(0, Math.min(1, n)) : 0;
  const cls = ratio >= 0.85 ? "score-bar high" : ratio >= 0.65 ? "score-bar mid" : "score-bar";
  const bar = node("div", cls);
  const fill = node("i");
  fill.style.width = (ratio * 100).toFixed(1) + "%";
  bar.appendChild(fill);
  wrap.appendChild(bar);
  return wrap;
}
function kv(container, key, value) {
  container.appendChild(node("dt", "", key));
  container.appendChild(node("dd", "", value));
}
function chevronSvg() {
  const s = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  s.setAttribute("viewBox", "0 0 24 24");
  s.setAttribute("fill", "none");
  s.setAttribute("stroke", "currentColor");
  s.setAttribute("stroke-width", "2.2");
  s.setAttribute("class", "chev");
  const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
  p.setAttribute("d", "m9 18 6-6-6-6");
  s.appendChild(p);
  return s;
}

const relationNames = { within_new: "批内去重", new_to_library: "入库去重" };
const decisionNames = { duplicate: "高置信重复", review: "疑似重复", distinct: "不重复", insufficient: "证据不足" };
const actionNames = {
  merged_within_new: "文件内部已合并",
  duplicate_in_library: "与库内经验重复（仅标注）",
  covered_by_library_duplicate: "该新经验已存在库内高置信重复",
  skipped_already_merged: "已随其他合并处理",
  held_for_review: "隔离待人工审核"
};
const reasonNames = {
  WITHIN_TASK_MERGE_THRESHOLD: "批次内 task 达到极度相似合并门槛",
  WITHIN_TASK_BELOW_MERGE_THRESHOLD: "批次内 task 低于合并门槛",
  TASK_THRESHOLD: "instructions 缺失，task 达到高置信阈值 0.85",
  FINAL_THRESHOLD: "综合分达到本次动态或预设高置信阈值",
  FINAL_REVIEW_THRESHOLD: "综合分进入本次动态或预设灰度区",
  TASK_REVIEW_THRESHOLD: "instructions 缺失，task 进入灰度区 0.80–0.85",
  INSTRUCTION_REVIEW_THRESHOLD: "instructions 高相似，进入复核",
  TASK_MISSING: "task 缺失",
  INSTRUCTIONS_MISSING_OR_NOT_COMPUTED: "instructions 缺失或未计算",
  GENERIC_CROSS_APP_REVIEW_ONLY: "通用经验跨 App 保护",
  CONTENT_GUARD_DOWNGRADED: "content 路径保护降级",
  CONTENT_GUARD_UNAVAILABLE: "content 保护信号不可用",
  BELOW_REVIEW_THRESHOLD: "低于疑似阈值",
  BELOW_REVIEW_UPPER_BOUND: "相似度上界不足，提前剪枝"
};
const viewMeta = {
  overview: ["去重总览看板", "输入规模、转化漏斗、判定分布与待复核工作量"],
  duplicates: ["高置信重复与合并血缘", "按最终幸存经验分组，支持检索与左右记录评分审计"],
  review: ["人工复核工作台", "批内去重展示合并及采用方，入库去重展示疑似与证据不足记录"],
  library: ["跨库只读检查", "跨库只标注重复并排除新增，不合并、不修改、不取舍库内经验"],
  quality: ["数据质量与运行参数", "定位输入缺失字段，查看分桶统计与完整运行配置快照"]
};

/* --- Sidebar & View Routing --- */
let currentView = "overview";
function setView(viewId) {
  currentView = viewId;
  if (document.body.classList.contains("mode-all")) {
    const el = $("view-" + viewId);
    if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
  } else {
    document.querySelectorAll(".view").forEach(v => v.classList.toggle("active", v.id === "view-" + viewId));
  }
  document.querySelectorAll("#side-nav .nav-item").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.view === viewId);
  });
  const meta = viewMeta[viewId] || viewMeta.overview;
  $("topbar-title").textContent = meta[0];
  $("topbar-desc").textContent = meta[1];
  closeMobileSidebar();
}
document.querySelectorAll("#side-nav .nav-item").forEach(btn => {
  btn.addEventListener("click", () => setView(btn.dataset.view));
});
function closeMobileSidebar() {
  $("sidebar").classList.remove("open");
  $("backdrop").classList.remove("open");
}
$("menu-btn").addEventListener("click", () => {
  $("sidebar").classList.toggle("open");
  $("backdrop").classList.toggle("open");
});
$("backdrop").addEventListener("click", closeMobileSidebar);
$("mode-tabs").addEventListener("click", () => {
  document.body.classList.remove("mode-all");
  $("mode-tabs").classList.add("active");
  $("mode-all").classList.remove("active");
  setView(currentView);
});
$("mode-all").addEventListener("click", () => {
  document.body.classList.add("mode-all");
  $("mode-all").classList.add("active");
  $("mode-tabs").classList.remove("active");
  $("topbar-title").textContent = "经验去重完整看板";
  $("topbar-desc").textContent = "全部审计模块平铺展示，适合全局浏览与导出打印";
});
$("print-btn").addEventListener("click", () => window.print());
$("jump-review-btn").addEventListener("click", () => setView("review"));

/* --- Sidebar Meta & Topbar Chip --- */
const isApply = report.mode === "apply";
const modeEl = $("side-mode");
modeEl.className = "run-mode " + (isApply ? "apply" : "report");
modeEl.lastElementChild.textContent = isApply ? "APPLY · 输出补丁" : "REPORT ONLY · 仅审计";

const sideMetaItems = [
  ["参数版本", report.parameter_version || "—"],
  ["运行耗时", fmt(report.duration_seconds, 3) + " s"],
  ["开始时间", report.started_at || "—"],
  ["向量模型", (report.embedding || {}).model || "—"]
];
for (const [k, v] of sideMetaItems) {
  const row = node("div", "run-meta-row");
  row.appendChild(node("span", "", k));
  const st = node("strong", "", v);
  st.title = String(v);
  row.appendChild(st);
  $("side-meta").appendChild(row);
}

const newIn = Number(input.new_experiences || 0);
const libIn = Number(input.library_experiences || 0);
const newOut = Number(output.new_experiences || 0);
const withinMerged = Number(output.within_new_merged || 0);
const afterWithin = Number(output.within_new_remaining ?? Math.max(0, newIn - withinMerged));
const crossDup = Number(output.cross_file_duplicates || 0);
const heldForReview = Number(output.held_for_review || 0);
const issues = report.data_issues || {};
const issueTotal = Object.values(issues).reduce((acc, v) => acc + Number(v || 0), 0);

(function renderThresholdAnalysis() {
  const summary = $("threshold-summary");
  const dynamic = thresholdAnalysis.status === "dynamic";
  summary.appendChild(badge(dynamic ? "动态双峰阈值" : "预设阈值回退", dynamic ? "green" : "orange"));
  summary.appendChild(badge("有效候选对 " + integer(thresholdAnalysis.sample_count), "blue"));
  summary.appendChild(badge("疑似下限 " + fmt(thresholdAnalysis.review_threshold, 4), "orange"));
  summary.appendChild(badge("高置信阈值 " + fmt(thresholdAnalysis.duplicate_threshold, 4), "green"));
  for (const [label, value] of [
    ["低相似峰", thresholdAnalysis.low_peak],
    ["高相似峰", thresholdAnalysis.high_peak],
    ["低谷", thresholdAnalysis.valley]
  ]) {
    if (value !== null && value !== undefined) summary.appendChild(badge(label + " " + fmt(value, 4)));
  }
  const reasons = thresholdAnalysis.reasons || [];
  $("threshold-details").textContent = reasons.length
    ? "回退原因：" + reasons.join(" · ")
    : "稳定性检查通过；灰度区取多组平滑曲线低谷平坦区域边界的中位数。";

  const svg = $("threshold-chart");
  const ns = "http://www.w3.org/2000/svg";
  function snode(tag, attrs, text) {
    const element = document.createElementNS(ns, tag);
    for (const [key, value] of Object.entries(attrs || {})) element.setAttribute(key, String(value));
    if (text !== undefined) element.textContent = String(text);
    return element;
  }
  const curves = thresholdAnalysis.curves || [];
  if (!curves.length) {
    svg.appendChild(snode("text", { x: 500, y: 165, "text-anchor": "middle", fill: "#64748b", "font-size": 16 }, "有效候选样本不足，本次使用预设阈值"));
    return;
  }
  const width = 1000;
  const height = 340;
  const margin = { left: 66, right: 24, top: 28, bottom: 54 };
  const plotW = width - margin.left - margin.right;
  const plotH = height - margin.top - margin.bottom;
  const xValues = curves.flatMap(curve => curve.x || []);
  const yValues = curves.flatMap(curve => curve.density || []);
  const xMin = Math.min(...xValues);
  const xMax = Math.max(...xValues);
  const yMax = Math.max(1e-9, ...yValues) * 1.08;
  const sx = value => margin.left + (Number(value) - xMin) / Math.max(1e-9, xMax - xMin) * plotW;
  const sy = value => margin.top + plotH - Number(value) / yMax * plotH;
  const review = Number(thresholdAnalysis.review_threshold);
  const duplicate = Number(thresholdAnalysis.duplicate_threshold);
  svg.appendChild(snode("rect", {
    x: sx(review), y: margin.top, width: Math.max(0, sx(duplicate) - sx(review)), height: plotH,
    fill: "#f59e0b", opacity: 0.15
  }));
  svg.appendChild(snode("rect", {
    x: sx(duplicate), y: margin.top, width: Math.max(0, width - margin.right - sx(duplicate)), height: plotH,
    fill: "#10b981", opacity: 0.06
  }));
  for (let index = 0; index <= 5; index++) {
    const value = xMin + (xMax - xMin) * index / 5;
    const x = sx(value);
    svg.appendChild(snode("line", { x1: x, y1: margin.top, x2: x, y2: margin.top + plotH, stroke: "#e2e8f0" }));
    svg.appendChild(snode("text", { x, y: height - 30, "text-anchor": "middle", fill: "#64748b", "font-size": 12 }, fmt(value, 2)));
  }
  for (let index = 0; index <= 4; index++) {
    const value = yMax * index / 4;
    const y = sy(value);
    svg.appendChild(snode("line", { x1: margin.left, y1: y, x2: width - margin.right, y2: y, stroke: "#e2e8f0" }));
    svg.appendChild(snode("text", { x: margin.left - 9, y: y + 4, "text-anchor": "end", fill: "#64748b", "font-size": 11 }, fmt(value, 2)));
  }
  curves.forEach((curve, index) => {
    const points = (curve.x || []).map((value, pointIndex) => sx(value) + "," + sy(curve.density[pointIndex])).join(" ");
    svg.appendChild(snode("polyline", {
      points, fill: "none", stroke: "#2563eb", "stroke-width": index === 1 ? 2.6 : 1.5,
      opacity: index === 1 ? 0.95 : 0.35
    }));
  });
  for (const [value, color, label, dash] of [
    [review, "#d97706", "疑似下限", ""],
    [duplicate, "#059669", "高置信阈值", ""],
    [thresholdAnalysis.low_peak, "#64748b", "低相似峰", "5 4"],
    [thresholdAnalysis.high_peak, "#64748b", "高相似峰", "5 4"],
    [thresholdAnalysis.valley, "#dc2626", "低谷", "3 3"]
  ]) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) continue;
    const x = sx(value);
    svg.appendChild(snode("line", { x1: x, y1: margin.top, x2: x, y2: margin.top + plotH, stroke: color, "stroke-width": 1.8, "stroke-dasharray": dash }));
    svg.appendChild(snode("text", { x, y: margin.top - 9, "text-anchor": "middle", fill: color, "font-size": 11 }, label));
  }
  svg.appendChild(snode("text", { x: margin.left + plotW / 2, y: height - 5, "text-anchor": "middle", fill: "#334155", "font-size": 13 }, "S_final"));
  const yTitle = snode("text", { x: 16, y: margin.top + plotH / 2, fill: "#334155", "font-size": 13, transform: "rotate(-90 16 " + (margin.top + plotH / 2) + ")", "text-anchor": "middle" }, "密度");
  svg.appendChild(yTitle);
})();

$("topbar-chip").textContent =
  "输入 " + integer(newIn) + " · 批内去重后 " + integer(afterWithin) + " · 库内重复 " + integer(crossDup) + " · 待新增 " + integer(newOut);

/* --- Hero KPI Cards & Sub KPI Strip --- */
const heroKpis = [
  {
    label: "新经验输入规模",
    value: integer(newIn),
    tag: "库基数 " + integer(libIn),
    tagCls: "",
    accent: "slate",
    subLeft: "本批次待去重新经验",
    subRight: "经验库 " + integer(libIn) + " 条",
    ratio: 100
  },
  {
    label: "批内去重后的经验数",
    value: integer(afterWithin),
    tag: "合并 " + integer(withinMerged) + " 条",
    tagCls: "blue",
    accent: "blue",
    subLeft: "task 极度相似组已收敛",
    subRight: "批内留存 " + pct(afterWithin, newIn),
    ratio: newIn ? Math.min(100, (afterWithin / newIn) * 100) : 0,
    target: "duplicates"
  },
  {
    label: "与库中重复的经验数",
    value: integer(crossDup),
    tag: "重复率 " + pct(crossDup, afterWithin),
    tagCls: crossDup ? "orange" : "green",
    accent: crossDup ? "orange" : "green",
    subLeft: "入库去重仅标注并排除",
    subRight: "查看明细 →",
    ratio: afterWithin ? Math.min(100, (crossDup / afterWithin) * 100) : 0,
    barCls: crossDup ? "orange" : "green",
    target: "duplicates"
  },
  {
    label: "库中待新增经验数",
    value: integer(newOut),
    tag: "净留存 " + pct(newOut, newIn),
    tagCls: "green",
    accent: "green",
    subLeft: "无库内重复且无需人工复核",
    subRight: "待新增 " + integer(newOut) + " 条",
    ratio: newIn ? Math.min(100, (newOut / newIn) * 100) : 0,
    barCls: "green"
  }
];

for (const item of heroKpis) {
  const card = node("div", "kpi-card " + item.accent + (item.target ? " clickable" : ""));
  const top = node("div", "kpi-top");
  top.appendChild(node("span", "kpi-label", item.label));
  top.appendChild(node("span", "kpi-tag " + item.tagCls, item.tag));
  card.appendChild(top);
  card.appendChild(node("div", "kpi-value", item.value));
  const sub = node("div", "kpi-sub");
  sub.appendChild(node("span", "", item.subLeft));
  sub.appendChild(node("span", "", item.subRight));
  card.appendChild(sub);
  const prog = node("div", "mini-progress " + (item.barCls || ""));
  const bar = node("i");
  bar.style.width = item.ratio.toFixed(1) + "%";
  prog.appendChild(bar);
  card.appendChild(prog);
  if (item.target) card.addEventListener("click", () => setView(item.target));
  $("hero-kpis").appendChild(card);
}

const subKpis = [
  ["文件内部合并经验", integer(withinMerged), "duplicates"],
  ["跨库重复（仅标注）", integer(crossDup), "duplicates"],
  ["隔离待审核新经验", integer(heldForReview), "review"],
  ["库内经验变更", 0, "library"],
  ["库内 instructions 变更", 0, "library"]
];
for (const [label, value, target] of subKpis) {
  const el = node("div", "sub-kpi" + (target ? " clickable" : ""));
  el.appendChild(node("span", "", label));
  el.appendChild(node("strong", "", value));
  if (target) el.addEventListener("click", () => setView(target));
  $("sub-kpis").appendChild(el);
}

/* --- Funnel Visualization --- */
$("funnel-rate-badge").textContent = "净留存率 " + pct(newOut, newIn);
const funnelSteps = [
  { label: "1. 新经验输入", sub: "原始待处理批次", val: newIn, cls: "s1", note: "基准 100%" },
  { label: "2. 内部去重后幸存", sub: "剔除内部合并 -" + integer(withinMerged), val: afterWithin, cls: "s2", note: pct(afterWithin, newIn) + " 留存" },
  { label: "3. 跨库重复排除", sub: "仅标注，不修改经验库", val: crossDup, cls: "s3", note: "占输入 " + pct(crossDup, newIn) },
  { label: "4. 疑似经验隔离", sub: "待人工审核，不进入新增", val: heldForReview, cls: "s3", note: "占输入 " + pct(heldForReview, newIn) },
  { label: "5. 最终新增经验", sub: "仅输出无重复且无疑似的经验", val: newOut, cls: "s4", note: "净留存 " + pct(newOut, newIn) }
];
for (const st of funnelSteps) {
  const row = node("div", "funnel-step");
  const l = node("div", "funnel-step-label", st.label);
  l.appendChild(node("span", "funnel-step-sub", st.sub));
  row.appendChild(l);
  const track = node("div", "funnel-track");
  const w = newIn ? Math.max(st.val > 0 ? 4 : 0, (st.val / newIn) * 100) : 0;
  const fill = node("div", "funnel-fill " + st.cls, w >= 18 ? pct(st.val, newIn) : "");
  fill.style.width = w.toFixed(1) + "%";
  track.appendChild(fill);
  row.appendChild(track);
  const v = node("div", "funnel-val");
  v.appendChild(node("strong", "", integer(st.val)));
  v.appendChild(node("span", "", st.note));
  row.appendChild(v);
  $("funnel").appendChild(row);
}

/* --- Candidate & Pruning Donut --- */
const candTotal = Number(scoring.candidate_pairs || 0);
const prunedTotal = Number(scoring.pruned_pairs || 0);
const computedTotal = Number(scoring.instruction_pairs_computed || 0);
const pruneRatio = candTotal > 0 ? Math.min(1, prunedTotal / candTotal) : 0;

(function renderDonut() {
  const r = 48;
  const circ = 2 * Math.PI * r;
  const dash = circ * pruneRatio;
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("width", "124");
  svg.setAttribute("height", "124");
  svg.setAttribute("viewBox", "0 0 124 124");
  const bg = document.createElementNS("http://www.w3.org/2000/svg", "circle");
  bg.setAttribute("cx", "62");
  bg.setAttribute("cy", "62");
  bg.setAttribute("r", String(r));
  bg.setAttribute("fill", "none");
  bg.setAttribute("stroke", "#e2e8f0");
  bg.setAttribute("stroke-width", "13");
  svg.appendChild(bg);
  const fg = document.createElementNS("http://www.w3.org/2000/svg", "circle");
  fg.setAttribute("cx", "62");
  fg.setAttribute("cy", "62");
  fg.setAttribute("r", String(r));
  fg.setAttribute("fill", "none");
  fg.setAttribute("stroke", "#2563eb");
  fg.setAttribute("stroke-width", "13");
  fg.setAttribute("stroke-linecap", "round");
  fg.setAttribute("stroke-dasharray", dash.toFixed(2) + " " + circ.toFixed(2));
  fg.setAttribute("transform", "rotate(-90 62 62)");
  svg.appendChild(fg);
  $("prune-donut").appendChild(svg);
  const center = node("div", "donut-center");
  center.appendChild(node("strong", "", pct(prunedTotal, candTotal, 1)));
  center.appendChild(node("span", "", "提前剪枝率"));
  $("prune-donut").appendChild(center);
})();

const effMetrics = [
  ["候选对总计", integer(candTotal)],
  ["提前剪枝对数", integer(prunedTotal)],
  ["精排计算 instructions", integer(computedTotal)],
  ["内部 / 跨库候选", integer((report.candidate_pairs || {}).within_new) + " / " + integer((report.candidate_pairs || {}).new_to_library)]
];
for (const [k, v] of effMetrics) {
  const box = node("div", "eff-item");
  box.appendChild(node("span", "", k));
  box.appendChild(node("strong", "", v));
  $("candidate-stats").appendChild(box);
}

/* --- Decision Distribution Stacked Bars & Table --- */
const segMeta = [
  ["duplicate", "c-dup", "green"],
  ["review", "c-rev", "orange"],
  ["distinct", "c-dis", ""],
  ["insufficient", "c-ins", "red"]
];
for (const relation of ["within_new", "new_to_library"]) {
  const counts = (report.decisions || {})[relation] || {};
  const total = segMeta.reduce((acc, [d]) => acc + Number(counts[d] || 0), 0);
  const sg = node("div", "stack-group");
  const sh = node("div", "stack-head");
  sh.appendChild(node("strong", "", relationNames[relation]));
  sh.appendChild(node("span", "muted", "合计 " + integer(total) + " 对"));
  sg.appendChild(sh);
  const sb = node("div", "stack-bar");
  for (const [decision, colorCls] of segMeta) {
    const c = Number(counts[decision] || 0);
    if (!c) continue;
    const seg = node("div", "stack-seg " + colorCls);
    seg.style.width = ((c / Math.max(1, total)) * 100).toFixed(2) + "%";
    seg.title = decisionNames[decision] + "：" + integer(c) + " (" + pct(c, total) + ")";
    sb.appendChild(seg);
  }
  sg.appendChild(sb);
  $("decision-stacks").appendChild(sg);

  for (const [decision, , kind] of segMeta) {
    const count = Number(counts[decision] || 0);
    const tr = node("tr");
    tr.appendChild(node("td", "", relationNames[relation]));
    const td = node("td");
    td.appendChild(badge(decisionNames[decision], kind));
    tr.appendChild(td);
    tr.appendChild(node("td", "num muted", pct(count, total)));
    tr.appendChild(node("td", "num", integer(count)));
    $("decision-rows").appendChild(tr);
  }
}

/* --- Review Reason Breakdown & Data Health --- */
(function renderReviewReasons() {
  const host = $("review-reason-chart");
  if (!reviews.length) {
    host.appendChild(empty("本次无待人工复核经验对，全部候选已完成自动判定"));
  } else {
    const freq = new Map();
    for (const p of reviews) {
      const list = (p.reasons && p.reasons.length) ? p.reasons : ["OTHER"];
      for (const r of list) freq.set(r, (freq.get(r) || 0) + 1);
    }
    const sorted = [...freq.entries()].sort((a, b) => b[1] - a[1]).slice(0, 6);
    const maxVal = Math.max(1, ...sorted.map(x => x[1]));
    const list = node("div", "reason-bars");
    for (const [code, cnt] of sorted) {
      const row = node("div", "reason-row");
      const head = node("div", "reason-row-head");
      head.appendChild(node("span", "truncate", reasonNames[code] || code));
      head.appendChild(node("strong", "num", integer(cnt) + " 次"));
      row.appendChild(head);
      const track = node("div", "reason-bar-track");
      const fill = node("div", "reason-bar-fill");
      fill.style.width = ((cnt / maxVal) * 100).toFixed(1) + "%";
      track.appendChild(fill);
      row.appendChild(track);
      list.appendChild(row);
    }
    host.appendChild(list);
  }

  const hb = node("div", "health-banner " + (issueTotal ? "warn" : "ok"));
  hb.appendChild(node("span", "", issueTotal
    ? "数据体检：发现 " + Object.keys(issues).length + " 类共 " + integer(issueTotal) + " 条异常记录"
    : "数据体检：未发现已记录的缺失或异常字段"));
  const btn = node("button", "btn sm", "查看详情");
  btn.type = "button";
  btn.addEventListener("click", () => setView("quality"));
  hb.appendChild(btn);
  $("health-banner-slot").appendChild(hb);
})();

/* --- Modal Comparison with Prev/Next Navigation --- */
let modalKeys = [];
let modalIndex = -1;

function pairScores(p) {
  const scores = [
    ["S_task", p.S_task],
    ["C_sym", p.C_sym],
    ["R_sym", p.R_sym],
    ["S_inst", p.S_inst],
    ["S_final", p.S_final],
    ["content Jaccard", p.content_jaccard],
    ["content LCS", p.content_lcs],
    ["content 综合", p.content_similarity]
  ];
  const grid = node("div", "score-grid");
  for (const [label, value] of scores) {
    const box = node("div", "score-card");
    const top = node("div", "score-card-top");
    top.appendChild(node("span", "", label));
    top.appendChild(node("strong", "", fmt(value, 4)));
    box.appendChild(top);
    const n = Number(value);
    const ratio = Number.isFinite(n) ? Math.max(0, Math.min(1, n)) : 0;
    const prog = node("div", "mini-progress " + (ratio >= 0.85 ? "green" : ratio >= 0.65 ? "orange" : ""));
    const bar = node("i");
    bar.style.width = (ratio * 100).toFixed(1) + "%";
    prog.appendChild(bar);
    box.appendChild(prog);
    grid.appendChild(box);
  }
  return grid;
}

function recordCard(title, record, other, sourceRef, adopted = false) {
  const card = node("div", "record-card");
  const head = node("div", "record-head");
  head.appendChild(node("h4", "", title));
  head.appendChild(badge(recordId(record), "mono blue"));
  if (adopted) head.appendChild(badge("✓ 采用此经验", "green"));
  card.appendChild(head);

  const body = node("div", "record-body");
  const fields = node("dl", "kv");
  kv(fields, "task", taskOf(record));
  kv(fields, "App / 包名", appOf(record));
  kv(fields, "confidence", record && record.confidence !== undefined ? record.confidence : "—");
  kv(fields, "date", (record && record.date) || "—");
  kv(fields, "source_ref", sourceRef || "—");
  body.appendChild(fields);

  const instWrap = node("div");
  const instHead = node("div", "record-section-title");
  const instructions = instructionsOf(record);
  instHead.appendChild(node("span", "", "instructions (" + instructions.length + ")"));
  instHead.appendChild(node("span", "muted", instructions.length ? "绿=相同 · 橙=本侧独有" : ""));
  instWrap.appendChild(instHead);

  const otherSet = new Set(instructionsOf(other).map(norm));
  const list = node("ul", "instruction-list");
  if (!instructions.length) {
    list.appendChild(node("li", "muted", "（空）"));
  } else {
    for (const instruction of instructions) {
      const common = otherSet.has(norm(instruction));
      const li = node("li", common ? "common" : "unique");
      li.appendChild(node("span", "inst-mark", common ? "✓" : "•"));
      li.appendChild(node("span", "", instruction));
      list.appendChild(li);
    }
  }
  instWrap.appendChild(list);
  body.appendChild(instWrap);

  const contentWrap = node("div");
  contentWrap.appendChild(node("div", "record-section-title", "content 原文"));
  contentWrap.appendChild(node("pre", "record-content", (record && record.content) || "（空）"));
  body.appendChild(contentWrap);

  card.appendChild(body);
  return card;
}

function renderModalPair(key) {
  const p = pairByKey.get(key);
  if (!p) return;
  $("dialog-title").textContent = p.left_id + "  ↔  " + p.right_id;
  if (modalKeys.length > 1 && modalIndex >= 0) {
    $("dialog-pos").style.display = "inline-flex";
    $("dialog-pos").textContent = (modalIndex + 1) + " / " + modalKeys.length;
    $("dialog-prev").disabled = modalIndex <= 0;
    $("dialog-next").disabled = modalIndex >= modalKeys.length - 1;
  } else {
    $("dialog-pos").style.display = "none";
    $("dialog-prev").disabled = true;
    $("dialog-next").disabled = true;
  }

  const body = $("dialog-body");
  body.replaceChildren();

  const summary = node("div", "pair-summary");
  summary.appendChild(badge(relationNames[p.relation] || p.relation, "blue"));
  summary.appendChild(badge(decisionNames[p.decision] || p.decision, p.decision === "duplicate" ? "green" : p.decision === "insufficient" ? "red" : "orange"));
  if (p.action) summary.appendChild(badge(actionNames[p.action] || p.action));
  for (const scope of p.app_scopes || []) summary.appendChild(badge(scope, "mono"));
  body.appendChild(summary);

  const lbar = node("div", "lineage-bar");
  for (const [k, v] of [["保留 ID (kept_id)", p.kept_id || "—"], ["被合并 ID (merged_id)", p.merged_id || "—"], ["最终幸存 ID (final_survivor_id)", p.final_survivor_id || "—"]]) {
    const ln = node("div", "lineage-node");
    ln.appendChild(node("span", "", k));
    ln.appendChild(node("strong", "", v));
    lbar.appendChild(ln);
  }
  body.appendChild(lbar);
  body.appendChild(pairScores(p));

  if ((p.reasons || []).length) {
    const reasons = node("div", "pair-summary");
    for (const reason of p.reasons) {
      reasons.appendChild(badge(reasonNames[reason] ? reasonNames[reason] + " (" + reason + ")" : reason, "orange"));
    }
    body.appendChild(reasons);
  }

  const adoptedId = p.relation === "within_new" && p.decision === "duplicate"
    ? (p.kept_id || p.final_survivor_id || "")
    : "";
  const compare = node("div", "compare");
  compare.appendChild(recordCard(
    "左侧经验",
    p.left_record,
    p.right_record,
    p.left_source_ref,
    Boolean(adoptedId) && String(recordId(p.left_record)) === String(adoptedId)
  ));
  compare.appendChild(recordCard(
    "右侧经验",
    p.right_record,
    p.left_record,
    p.right_source_ref,
    Boolean(adoptedId) && String(recordId(p.right_record)) === String(adoptedId)
  ));
  body.appendChild(compare);
  body.scrollTop = 0;
}

function openPair(key, contextKeys) {
  modalKeys = Array.isArray(contextKeys) && contextKeys.length ? contextKeys : [key];
  modalIndex = modalKeys.indexOf(key);
  if (modalIndex < 0) modalIndex = 0;
  renderModalPair(key);
  const dialog = $("pair-dialog");
  if (!dialog.open) {
    if (typeof dialog.showModal === "function") dialog.showModal();
    else dialog.setAttribute("open", "");
  }
}

$("dialog-prev").addEventListener("click", () => {
  if (modalIndex > 0) {
    modalIndex -= 1;
    renderModalPair(modalKeys[modalIndex]);
  }
});
$("dialog-next").addEventListener("click", () => {
  if (modalIndex < modalKeys.length - 1) {
    modalIndex += 1;
    renderModalPair(modalKeys[modalIndex]);
  }
});
$("dialog-close").addEventListener("click", () => $("pair-dialog").close());
$("pair-dialog").addEventListener("click", event => {
  if (event.target === $("pair-dialog")) $("pair-dialog").close();
});
document.addEventListener("keydown", event => {
  const dialog = $("pair-dialog");
  if (!dialog.open) return;
  if (event.key === "ArrowLeft" && modalIndex > 0) {
    event.preventDefault();
    modalIndex -= 1;
    renderModalPair(modalKeys[modalIndex]);
  } else if (event.key === "ArrowRight" && modalIndex < modalKeys.length - 1) {
    event.preventDefault();
    modalIndex += 1;
    renderModalPair(modalKeys[modalIndex]);
  }
});

function inspectButton(p, contextKeys) {
  const button = node("button", "btn sm", "查看对比");
  button.type = "button";
  button.addEventListener("click", () => openPair(p._key, contextKeys));
  return button;
}

/* --- High Confidence Duplicate Groups --- */
function findRecord(id) {
  const retained = newRecords.find(r => String(recordId(r)) === String(id));
  if (retained) return retained;
  for (const p of high) {
    if (String(p.left_id) === String(id)) return p.left_record;
    if (String(p.right_id) === String(id)) return p.right_record;
  }
  return null;
}

function buildDuplicateGroups() {
  const redirects = new Map();
  for (const p of high) {
    if (p.action === "merged_within_new" && p.merged_id && (p.final_survivor_id || p.kept_id)) {
      redirects.set(p.merged_id, p.final_survivor_id || p.kept_id);
    }
  }
  function resolve(id) {
    let current = id;
    let steps = 0;
    const seen = new Set();
    while (redirects.has(current) && !seen.has(current) && steps++ < 100) {
      seen.add(current);
      current = redirects.get(current);
    }
    return current;
  }
  const groups = new Map();
  for (const p of high) {
    const survivor = resolve(p.final_survivor_id || p.kept_id || p.left_id);
    if (!groups.has(survivor)) groups.set(survivor, { id: survivor, pairs: [], members: new Set(), rawMembers: new Set() });
    const group = groups.get(survivor);
    group.pairs.push(p);
    [p.left_id, p.right_id, p.merged_id, p.kept_id, p.final_survivor_id].filter(Boolean).forEach(id => {
      group.members.add(resolve(id));
      group.rawMembers.add(id);
    });
  }
  return [...groups.values()].sort((a, b) => b.pairs.length - a.pairs.length || String(a.id).localeCompare(String(b.id)));
}

const allGroups = buildDuplicateGroups();
$("badge-duplicates").textContent = integer(allGroups.length);

function renderDuplicateGroups() {
  const q = norm($("dup-search").value);
  const rel = $("dup-relation").value;
  const host = $("duplicate-groups");
  host.replaceChildren();

  const filtered = allGroups.filter(group => {
    const main = findRecord(group.id);
    const relMatch = !rel || group.pairs.some(p => p.relation === rel);
    if (!relMatch) return false;
    if (!q) return true;
    const hay = norm([group.id, taskOf(main), ...group.rawMembers, ...group.pairs.flatMap(p => [taskOf(p.left_record), taskOf(p.right_record)])].join(" "));
    return hay.includes(q);
  });

  $("dup-count").textContent = "显示 " + integer(filtered.length) + " / " + integer(allGroups.length) + " 个合并血缘组（共 " + integer(high.length) + " 个高置信经验对）";
  if (!filtered.length) {
    host.appendChild(empty(allGroups.length ? "没有符合筛选条件的合并分组" : "本次没有高置信重复经验对"));
    return;
  }

  for (const group of filtered) {
    const visiblePairs = rel ? group.pairs.filter(p => p.relation === rel) : group.pairs;
    const groupKeys = visiblePairs.map(p => p._key);
    const details = node("details", "group");
    if (filtered.length <= 3) details.open = true;

    const summary = node("summary");
    const left = node("div", "group-head-left");
    left.appendChild(chevronSvg());
    const main = findRecord(group.id);
    left.appendChild(badge(group.id, "mono green"));
    left.appendChild(node("span", "truncate", taskOf(main)));
    summary.appendChild(left);

    const right = node("div", "group-head-right");
    right.appendChild(badge(group.rawMembers.size + " 条关联经验", "blue"));
    right.appendChild(badge(visiblePairs.length + " 个审计对"));
    summary.appendChild(right);
    details.appendChild(summary);

    const body = node("div", "group-body");
    const members = node("div", "lineage-strip");
    members.appendChild(node("span", "lineage-label", "血缘成员"));
    for (const id of [...group.rawMembers].sort()) {
      const isSurvivor = String(id) === String(group.id);
      members.appendChild(badge(isSurvivor ? "★ " + id : id, isSurvivor ? "mono green" : "mono"));
    }
    body.appendChild(members);

    const wrap = node("div", "table-wrap");
    const table = node("table");
    table.innerHTML = "<thead><tr><th>左侧 ID</th><th>右侧 ID</th><th>关系</th><th>执行动作</th><th class='num'>S_task</th><th class='num'>S_final</th><th>操作</th></tr></thead>";
    const tbody = node("tbody");
    for (const p of visiblePairs) {
      const tr = node("tr");
      tr.appendChild(node("td", "mono", p.left_id));
      tr.appendChild(node("td", "mono", p.right_id));
      tr.appendChild(node("td", "", relationNames[p.relation] || p.relation));
      const actTd = node("td");
      actTd.appendChild(badge(actionNames[p.action] || p.action || "—", p.action === "duplicate_in_library" ? "blue" : "green"));
      tr.appendChild(actTd);
      const tTd = node("td", "num");
      tTd.appendChild(scoreBarNode(p.S_task, 4));
      tr.appendChild(tTd);
      const fTd = node("td", "num");
      fTd.appendChild(scoreBarNode(p.S_final, 4));
      tr.appendChild(fTd);
      const op = node("td");
      op.appendChild(inspectButton(p, groupKeys));
      tr.appendChild(op);
      tbody.appendChild(tr);
    }
    table.appendChild(tbody);
    wrap.appendChild(table);
    body.appendChild(wrap);
    details.appendChild(body);
    host.appendChild(details);
  }
}

$("dup-search").addEventListener("input", renderDuplicateGroups);
$("dup-relation").addEventListener("change", renderDuplicateGroups);
$("dup-expand-all").addEventListener("click", () => $("duplicate-groups").querySelectorAll("details.group").forEach(d => d.open = true));
$("dup-collapse-all").addEventListener("click", () => $("duplicate-groups").querySelectorAll("details.group").forEach(d => d.open = false));
renderDuplicateGroups();

/* --- Human Review Workbench --- */
$("badge-review").textContent = integer(reviewItems.length);
if (!reviewItems.length) $("badge-review").classList.remove("warn");

let activeReviewRel = "";
const appScopes = [...new Set(reviewItems.flatMap(p => p.app_scopes || []))].sort();
for (const scope of appScopes) {
  const option = node("option", "", scope);
  option.value = scope;
  $("review-app").appendChild(option);
}
const reviewReasons = [...new Set(reviewItems.flatMap(p => p.reasons || []))].sort();
for (const reason of reviewReasons) {
  const option = node("option", "", reasonNames[reason] || reason);
  option.value = reason;
  $("review-reason").appendChild(option);
}

document.querySelectorAll("#review-rel-tabs .pill-tab").forEach(tab => {
  tab.addEventListener("click", () => {
    activeReviewRel = tab.dataset.rel || "";
    document.querySelectorAll("#review-rel-tabs .pill-tab").forEach(t => t.classList.toggle("active", t === tab));
    renderReviews();
  });
});

function renderReviews() {
  const query = norm($("review-search").value);
  const scope = $("review-app").value;
  const reason = $("review-reason").value;
  const sort = $("review-sort").value;

  const filtered = reviewItems.filter(p => {
    if (activeReviewRel && p.relation !== activeReviewRel) return false;
    const haystack = norm([p.left_id, p.right_id, taskOf(p.left_record), taskOf(p.right_record), p.left_source_ref, p.right_source_ref].join(" "));
    return (!query || haystack.includes(query))
      && (!scope || (p.app_scopes || []).includes(scope))
      && (!reason || (p.reasons || []).includes(reason));
  });

  filtered.sort((a, b) => {
    if (sort === "id") return String(a.left_id).localeCompare(String(b.left_id)) || String(a.right_id).localeCompare(String(b.right_id));
    const field = sort === "task" ? "S_task" : sort === "inst" ? "S_inst" : "S_final";
    return (b[field] ?? -Infinity) - (a[field] ?? -Infinity) || String(a.left_id).localeCompare(String(b.left_id));
  });

  $("review-count").textContent = "显示 " + integer(filtered.length) + " / " + integer(reviewItems.length) + " 个批内去重 / 入库复核经验对";
  const container = $("review-table");
  container.replaceChildren();
  if (!filtered.length) {
    container.appendChild(empty(reviewItems.length ? "没有符合当前筛选条件的经验对" : "本次没有批内去重或入库复核记录"));
    return;
  }

  const keys = filtered.map(p => p._key);
  const wrap = node("div", "table-wrap");
  const table = node("table");
  table.innerHTML = "<thead><tr><th>经验对与 task 摘要</th><th>关系 / 判定</th><th class='num'>S_task</th><th class='num'>S_inst</th><th class='num'>S_final</th><th>触发原因</th><th>操作</th></tr></thead>";
  const tbody = node("tbody");
  for (const p of filtered) {
    const tr = node("tr");
    const ids = node("td", "pair-cell");
    ids.appendChild(node("div", "ids", p.left_id + " ↔ " + p.right_id));
    const tasksText = taskOf(p.left_record) + "  /  " + taskOf(p.right_record);
    const tEl = node("div", "tasks", tasksText);
    tEl.title = tasksText;
    ids.appendChild(tEl);
    tr.appendChild(ids);

    const statusTd = node("td");
    const stack = node("div", "reason-tags");
    stack.appendChild(badge(relationNames[p.relation] || p.relation, "blue"));
    stack.appendChild(badge(decisionNames[p.decision] || p.decision, p.decision === "duplicate" ? "green" : p.decision === "insufficient" ? "red" : "orange"));
    statusTd.appendChild(stack);
    tr.appendChild(statusTd);

    for (const field of ["S_task", "S_inst", "S_final"]) {
      const td = node("td", "num");
      td.appendChild(scoreBarNode(p[field], 4));
      tr.appendChild(td);
    }

    const reasonsTd = node("td");
    const rbox = node("div", "reason-tags");
    for (const item of p.reasons || []) rbox.appendChild(badge(reasonNames[item] || item));
    reasonsTd.appendChild(rbox);
    tr.appendChild(reasonsTd);

    const op = node("td");
    op.appendChild(inspectButton(p, keys));
    tr.appendChild(op);
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  wrap.appendChild(table);
  container.appendChild(wrap);
}

for (const id of ["review-search", "review-app", "review-reason", "review-sort"]) {
  $(id).addEventListener(id === "review-search" ? "input" : "change", renderReviews);
}
$("review-reset").addEventListener("click", () => {
  $("review-search").value = "";
  $("review-app").value = "";
  $("review-reason").value = "";
  $("review-sort").value = "final";
  activeReviewRel = "";
  document.querySelectorAll("#review-rel-tabs .pill-tab").forEach((t, i) => t.classList.toggle("active", i === 0));
  renderReviews();
});
renderReviews();

/* --- Library Updates Diff --- */
$("badge-library").textContent = integer(libraryUpdates.length);

function renderLibraryUpdates() {
  const q = norm($("lib-search").value);
  const host = $("library-updates");
  host.replaceChildren();

  const filtered = libraryUpdates.filter(u => {
    if (!q) return true;
    const hay = norm([
      u.library_experience_id,
      ...(u.source_new_experience_ids || []),
      ...(u.added_instructions || []),
      ...(u.merged_instructions || [])
    ].join(" "));
    return hay.includes(q);
  });

  $("lib-count").textContent = "显示 " + integer(filtered.length) + " / " + integer(libraryUpdates.length) + " 条库内经验更新（累计新增 " + integer(output.library_instructions_added) + " 条 instructions）";
  if (!filtered.length) {
    host.appendChild(empty(libraryUpdates.length ? "没有符合筛选条件的库内更新记录" : "本次没有库内 instructions 更新"));
    return;
  }

  for (const update of filtered) {
    const details = node("details", "group");
    if (filtered.length <= 3) details.open = true;

    const summary = node("summary");
    const left = node("div", "group-head-left");
    left.appendChild(chevronSvg());
    left.appendChild(badge(update.library_experience_id, "mono blue"));
    left.appendChild(node("span", "muted", "合并自 " + (update.source_new_experience_ids || []).length + " 条新经验"));
    summary.appendChild(left);

    const right = node("div", "group-head-right");
    right.appendChild(badge("+" + (update.added_instructions || []).length + " 条新增", "green"));
    right.appendChild(badge("合并后共 " + (update.merged_instructions || []).length + " 条"));
    summary.appendChild(right);
    details.appendChild(summary);

    const body = node("div", "group-body");
    const sources = node("div", "lineage-strip");
    sources.appendChild(node("span", "lineage-label", "来源新经验"));
    for (const id of update.source_new_experience_ids || []) sources.appendChild(badge(id, "mono"));
    body.appendChild(sources);

    const addedSet = new Set((update.added_instructions || []).map(norm));
    const original = (update.merged_instructions || []).filter(item => !addedSet.has(norm(item)));

    const diff = node("div", "diff-grid");
    for (const [title, items, isFinal] of [["原有 instructions", original, false], ["合并后 instructions", update.merged_instructions || [], true]]) {
      const box = node("div", "diff-box");
      const head = node("div", "diff-box-head");
      head.appendChild(node("span", "", title));
      head.appendChild(badge(items.length + " 条", isFinal ? "green" : ""));
      box.appendChild(head);

      const list = node("ul", "instruction-list");
      if (!items.length) {
        list.appendChild(node("li", "muted", "（空）"));
      } else {
        for (const item of items) {
          const isAdded = isFinal && addedSet.has(norm(item));
          const li = node("li", isAdded ? "added" : "");
          li.appendChild(node("span", "inst-mark", isAdded ? "+" : "·"));
          li.appendChild(node("span", "", item));
          list.appendChild(li);
        }
      }
      box.appendChild(list);
      diff.appendChild(box);
    }
    body.appendChild(diff);

    if ((update.matches || []).length) {
      const wrap = node("div", "table-wrap");
      const table = node("table");
      table.innerHTML = "<thead><tr><th>新经验 ID</th><th>库内经验 ID</th><th class='num'>S_task</th><th class='num'>S_inst</th><th class='num'>S_final</th></tr></thead>";
      const tbody = node("tbody");
      for (const match of update.matches) {
        const tr = node("tr");
        tr.appendChild(node("td", "mono", match.left_id));
        tr.appendChild(node("td", "mono", match.right_id));
        for (const f of ["S_task", "S_inst", "S_final"]) {
          const td = node("td", "num");
          td.appendChild(scoreBarNode(match[f], 4));
          tr.appendChild(td);
        }
        tbody.appendChild(tr);
      }
      table.appendChild(tbody);
      wrap.appendChild(table);
      body.appendChild(wrap);
    }
    details.appendChild(body);
    host.appendChild(details);
  }
}

$("lib-search").addEventListener("input", renderLibraryUpdates);
$("lib-expand-all").addEventListener("click", () => $("library-updates").querySelectorAll("details.group").forEach(d => d.open = true));
$("lib-collapse-all").addEventListener("click", () => $("library-updates").querySelectorAll("details.group").forEach(d => d.open = false));
renderLibraryUpdates();

/* --- Quality, Buckets & Config --- */
const qBadge = $("badge-quality");
if (issueTotal > 0) {
  qBadge.textContent = integer(issueTotal);
  qBadge.classList.add("red");
} else {
  qBadge.textContent = "OK";
  qBadge.classList.add("green");
}

if (!Object.keys(issues).length) {
  $("data-issues").appendChild(empty("未发现已记录的数据质量问题"));
} else {
  const wrap = node("div", "table-wrap");
  const table = node("table");
  table.innerHTML = "<thead><tr><th>问题类型</th><th class='num'>占比</th><th class='num'>数量</th></tr></thead>";
  const tbody = node("tbody");
  const entries = Object.entries(issues).sort((a, b) => Number(b[1]) - Number(a[1]));
  for (const [issue, count] of entries) {
    const tr = node("tr");
    tr.appendChild(node("td", "mono", issue));
    tr.appendChild(node("td", "num muted", pct(count, issueTotal)));
    tr.appendChild(node("td", "num", integer(count)));
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  wrap.appendChild(table);
  $("data-issues").appendChild(wrap);
}

kv($("run-info"), "运行模式", isApply ? "apply（输出筛选结果）" : (report.mode || "report_only") + "（仅审计）");
kv($("run-info"), "开始时间", report.started_at || "—");
kv($("run-info"), "运行耗时", fmt(report.duration_seconds, 3) + " 秒");
kv($("run-info"), "参数版本", report.parameter_version || "—");
kv($("run-info"), "Embedding 模型", (report.embedding || {}).model || "—");
kv($("run-info"), "新经验 / 库基数", integer(newIn) + " / " + integer(libIn));

const buckets = report.bucket_sizes;
if (buckets && typeof buckets === "object" && Object.keys(buckets).length) {
  const bgrid = node("div", "bucket-grid");
  const entries = Object.entries(buckets).sort((a, b) => Number(b[1] || 0) - Number(a[1] || 0));
  for (const [k, v] of entries) {
    const chip = node("div", "bucket-chip");
    chip.appendChild(node("span", "mono", k));
    chip.appendChild(node("strong", "", typeof v === "object" ? JSON.stringify(v) : integer(v)));
    bgrid.appendChild(chip);
  }
  $("bucket-stats").appendChild(bgrid);
} else {
  $("bucket-panel").style.display = "none";
}

const configText = JSON.stringify({ config: report.config, bucket_sizes: report.bucket_sizes }, null, 2);
$("config-json").textContent = configText;
$("copy-config-btn").addEventListener("click", async () => {
  const btn = $("copy-config-btn");
  try {
    await navigator.clipboard.writeText(configText);
    btn.textContent = "已复制 ✓";
    setTimeout(() => { btn.textContent = "复制 JSON"; }, 1600);
  } catch {
    btn.textContent = "请手动选择复制";
    setTimeout(() => { btn.textContent = "复制 JSON"; }, 1800);
  }
});
</script>
</body>
</html>
"""
