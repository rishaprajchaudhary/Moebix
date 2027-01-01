// Copyright (c) 2027 Rishap Raj Chaudhary
// SPDX-License-Identifier: MIT
// web_ui.hpp — Embedded zero-dependency Moebix Workstation Web UI (MSVC C2026-safe chunked literals).
#pragma once

#include <string>

namespace ext_loop {

inline const std::string & web_ui_html() {
    static const char * const kCss1 = R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<script>
try {
  var s = localStorage.getItem("color-scheme");
  if (s === "light" || s === "dark") {
    document.querySelector('meta[name="color-scheme"]').content = s;
  }
} catch (_) {}
</script>
<title>Moebix</title>
<style>
:root {
  color-scheme: light dark;
  --bg:        light-dark(#f9fafb, #0d0e11);
  --bg-1:      light-dark(#ffffff, #131519);
  --bg-2:      light-dark(#f2f4f7, #1a1d23);
  --bg-3:      light-dark(#e6e9ef, #232730);
  --line:      light-dark(#e5e7eb, #22262f);
  --line-hi:   light-dark(#cfd5df, #333845);
  --fg:        light-dark(#111318, #e7e9ee);
  --fg-2:      light-dark(#4b5563, #8f96a6);
  --fg-3:      light-dark(#6b7280, #626977);
  --accent:    light-dark(#1d4ed8, #3b82f6);
  --ok:        light-dark(#059669, #10b981);
  --err:       light-dark(#dc2626, #ef4444);
  --code-bg:   light-dark(#111318, #090a0d);
  --code-fg:   #dce1ea;
  --syn-kw:    #93c5fd;
  --syn-str:   #86efac;
  --syn-num:   #fcd34d;
  --syn-cm:    #6b7280;
  --syn-ty:    #c4b5fd;
  --mono:      ui-monospace, "Cascadia Code", Consolas, "SF Mono", Menlo, monospace;
  --sans:      -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
  accent-color: var(--accent);
  scrollbar-color: var(--line-hi) transparent;
}
:root:has(> head > meta[name="color-scheme"][content="dark"])  { color-scheme: dark; }
:root:has(> head > meta[name="color-scheme"][content="light"]) { color-scheme: light; }

*, *::before, *::after { box-sizing: border-box; }
[hidden] { display: none !important; }
::selection { background: color-mix(in srgb, var(--accent) 26%, transparent); }

html, body {
  margin: 0; height: 100%; overflow: hidden;
  font-family: var(--sans); font-size: 14px; line-height: 1.58;
  background: var(--bg); color: var(--fg);
  -webkit-font-smoothing: antialiased;
}
.sr-only {
  position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px;
  overflow: hidden; clip: rect(0,0,0,0); white-space: nowrap; border: 0;
}

/* Workstation Shell */
.shell { display: flex; height: 100dvh; width: 100vw; overflow: hidden; }

/* Slim 48px Navigation Rail */
.rail {
  width: 48px; flex-shrink: 0; background: var(--bg);
  border-right: 1px solid var(--line);
  display: flex; flex-direction: column; align-items: center;
  padding: 10px 0 12px; gap: 4px; z-index: 30;
}
.rail-mark {
  width: 32px; height: 32px; border-radius: 7px; border: 0; background: transparent;
  color: var(--fg); display: grid; place-items: center; cursor: pointer; margin-bottom: 8px;
}
.rail-mark:hover { background: var(--bg-2); }
.rail-btn {
  position: relative; width: 34px; height: 34px; border-radius: 7px; border: 0;
  background: transparent; color: var(--fg-2); display: grid; place-items: center;
  cursor: pointer; transition: background 0.12s, color 0.12s;
}
.rail-btn:hover { background: var(--bg-2); color: var(--fg); }
.rail-btn.active { background: var(--bg-2); color: var(--fg); }
.rail-btn.active::before {
  content: ""; position: absolute; left: -7px; top: 8px; bottom: 8px;
  width: 2.5px; border-radius: 0 2px 2px 0; background: var(--fg);
}
.rail-gap { flex: 1; }

/* Collapsible History Sidebar */
.history-drawer {
  width: 248px; flex-shrink: 0; background: var(--bg-1);
  border-right: 1px solid var(--line);
  display: flex; flex-direction: column; min-height: 0;
}
.drawer-top {
  height: 44px; padding: 0 12px; border-bottom: 1px solid var(--line);
  display: flex; align-items: center; justify-content: space-between;
  font-size: 12.5px; font-weight: 600; color: var(--fg-2);
}
.drawer-items { flex: 1; overflow-y: auto; padding: 6px; display: flex; flex-direction: column; gap: 1px; }
.chat-item {
  display: flex; align-items: center; gap: 6px; padding: 6px 8px; border-radius: 6px;
  cursor: pointer; font-size: 12.5px; color: var(--fg-2);
}
.chat-item:hover { background: var(--bg-2); color: var(--fg); }
.chat-item.active { background: var(--bg-2); color: var(--fg); font-weight: 500; }
.chat-item-t { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.chat-item-x {
  background: none; border: 0; color: var(--fg-3); cursor: pointer;
  padding: 0 4px; border-radius: 4px; opacity: 0; font-size: 14px; line-height: 1;
}
.chat-item:hover .chat-item-x, .chat-item.active .chat-item-x { opacity: 1; }
.chat-item-x:hover { color: var(--err); background: var(--bg-3); }
.drawer-bot {
  padding: 8px; border-top: 1px solid var(--line); display: flex; gap: 6px;
}

/* Main Stage */
.main { flex: 1; min-width: 0; display: flex; flex-direction: column; position: relative; }

/* 44px Utility Header */
.hdr {
  height: 44px; flex-shrink: 0; padding: 0 14px;
  border-bottom: 1px solid var(--line); background: var(--bg);
  display: flex; align-items: center; gap: 8px;
}
.hdr-brand { font-size: 13.5px; font-weight: 700; letter-spacing: -0.015em; }
.hdr-slash { color: var(--line-hi); font-size: 14px; user-select: none; }
.hdr-model {
  appearance: none; field-sizing: content; background: transparent; color: var(--fg);
  border: 1px solid transparent; border-radius: 6px;
  padding: 3px 20px 3px 7px; font: inherit; font-size: 12.5px; font-weight: 500;
  cursor: pointer; max-width: 260px; text-overflow: ellipsis;
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='11' height='11' viewBox='0 0 16 16'%3E%3Cpath d='M4 6l4 4 4-4' fill='none' stroke='%23888' stroke-width='1.8' stroke-linecap='round'/%3E%3C/svg%3E");
  background-repeat: no-repeat; background-position: right 5px center;
}
.hdr-model:hover { background-color: var(--bg-2); border-color: var(--line); }
.hdr-spec { font-family: var(--mono); font-size: 11.5px; color: var(--fg-3); }

.hdr-right { margin-left: auto; display: flex; align-items: center; gap: 10px; }
.status-ind {
  display: inline-flex; align-items: center; gap: 6px;
  font-family: var(--mono); font-size: 11.5px; color: var(--fg-2);
}
.dot { width: 6px; height: 6px; border-radius: 50%; background: var(--fg-3); }
.dot.ok { background: var(--ok); }
.dot.busy { background: var(--accent); animation: blink 1s infinite; }
.dot.err { background: var(--err); }
@keyframes blink { 0%,100%{opacity:.3} 50%{opacity:1} }
@media (prefers-reduced-motion: reduce) { .dot.busy { animation: none; } }

.hdr-metric {
  font-family: var(--mono); font-size: 11.5px; color: var(--fg-2);
  padding-left: 10px; border-left: 1px solid var(--line);
  font-variant-numeric: tabular-nums;
}
.hdr-metric b { color: var(--fg); font-weight: 600; }

.ibtn {
  width: 28px; height: 28px; border-radius: 6px; border: 1px solid transparent;
  background: transparent; color: var(--fg-2); display: grid; place-items: center; cursor: pointer;
}
.ibtn:hover { background: var(--bg-2); color: var(--fg); }

.theme-btn .ic-sun { display: none; }
.theme-btn .ic-moon { display: inline-flex; }
@media (prefers-color-scheme: dark) {
  :root:not(:has(> head > meta[name="color-scheme"][content="light"])) .theme-btn .ic-sun { display: inline-flex; }
  :root:not(:has(> head > meta[name="color-scheme"][content="light"])) .theme-btn .ic-moon { display: none; }
}
:root:has(> head > meta[name="color-scheme"][content="dark"]) .theme-btn .ic-sun { display: inline-flex; }
:root:has(> head > meta[name="color-scheme"][content="dark"]) .theme-btn .ic-moon { display: none; }

/* Views */
.view { flex: 1; min-height: 0; display: none; flex-direction: column; position: relative; }
.view.active { display: flex; }

/* Chat Empty vs Active State */
.view-chat.empty .chat-scroll { display: none; }
.view-chat.empty .composer-dock {
  flex: 1; display: flex; flex-direction: column; justify-content: center;
  padding-bottom: 10vh;
}
.empty-head {
  display: none; max-width: 740px; width: 100%; margin: 0 auto 18px;
  text-align: left; padding: 0 2px;
}
.view-chat.empty .empty-head { display: block; }
.empty-head-row { display: flex; align-items: center; gap: 10px; margin-bottom: 5px; }
.empty-head h1 { margin: 0; font-size: 18px; font-weight: 700; letter-spacing: -0.02em; }
.empty-head p { margin: 0; font-family: var(--mono); font-size: 12px; color: var(--fg-2); }

/* Chat Stream */
.chat-scroll { flex: 1; overflow-y: auto; padding: 24px 18px 28px; }
.chat-col { max-width: 740px; margin: 0 auto; display: flex; flex-direction: column; gap: 22px; }

.jump-btn {
  position: absolute; left: 50%; bottom: 118px; transform: translateX(-50%);
  padding: 5px 12px; border-radius: 999px; border: 1px solid var(--line-hi);
  background: var(--bg-1); color: var(--fg); font-size: 12px; font-weight: 600;
  cursor: pointer; z-index: 15; box-shadow: 0 4px 14px rgba(0,0,0,0.28);
}
.jump-btn:hover { background: var(--bg-2); }

/* Messages */
.msg { display: flex; flex-direction: column; gap: 8px; }
.msg.user { align-items: flex-end; }
.u-bubble {
  background: var(--bg-2); border: 1px solid var(--line); color: var(--fg);
  border-radius: 10px 10px 3px 10px; padding: 9px 13px; max-width: 80%;
  white-space: pre-wrap; word-break: break-word;
}
.u-acts { display: flex; gap: 2px; opacity: 0; transition: opacity 0.12s; }
.msg.user:hover .u-acts { opacity: 1; }

.msg.assistant { align-items: stretch; }
)HTML";

    static const char * const kCss2 = R"HTML(
/* Reasoning Disclosure (minimal hairline, preserves user open/close state) */
details.reason {
  border: 1px solid var(--line); border-radius: 8px;
  background: var(--bg-1); overflow: hidden; margin-bottom: 2px;
}
details.reason > summary {
  list-style: none; display: flex; align-items: center; gap: 8px;
  padding: 7px 11px; cursor: pointer; font-size: 12.5px; color: var(--fg-2);
}
details.reason > summary::-webkit-details-marker { display: none; }
details.reason > summary::before {
  content: ""; inline-size: 12px; block-size: 12px; flex-shrink: 0;
  background-color: currentColor;
  mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Cpath d='M4 6l4 4 4-4' fill='none' stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E") no-repeat center / contain;
  rotate: -90deg;
}
details.reason[open] > summary::before { rotate: 0deg; }
.r-lbl { font-weight: 600; color: var(--fg); }
.r-meta { font-family: var(--mono); font-size: 11.5px; color: var(--fg-3); }
.r-tag {
  margin-left: auto; font-family: var(--mono); font-size: 11px; color: var(--fg-2);
  padding: 1px 6px; border-radius: 4px; background: var(--bg-2); border: 1px solid var(--line);
}
@media (prefers-reduced-motion: no-preference) {
  details.reason > summary::before { transition: rotate 0.16s ease; }
  details.reason::details-content {
    interpolate-size: allow-keywords; overflow: clip; contain: layout;
    transition: block-size 0.2s ease, content-visibility 0.2s ease allow-discrete;
  }
  details.reason:not([open])::details-content { block-size: 0; }
}
.reason-body {
  padding: 9px 12px 11px 30px; border-top: 1px solid var(--line);
  font-family: var(--mono); font-size: 12px; line-height: 1.54; color: var(--fg-2);
  white-space: pre-wrap; word-break: break-word; max-height: 360px; overflow-y: auto;
}

/* Markdown & Syntax Highlighting */
.md { word-break: break-word; color: var(--fg); }
.md p { margin: 0 0 10px; }
.md p:last-child { margin-bottom: 0; }
.md h1, .md h2, .md h3 { margin: 14px 0 6px; font-weight: 700; line-height: 1.3; }
.md h1 { font-size: 17.5px; } .md h2 { font-size: 15.5px; } .md h3 { font-size: 14.2px; }
.md ul, .md ol { margin: 4px 0 10px; padding-left: 20px; }
.md li { margin-bottom: 3px; }
.md blockquote {
  margin: 8px 0; padding: 5px 12px; border-left: 2px solid var(--line-hi);
  color: var(--fg-2); background: var(--bg-1);
}
.md code.inl {
  font-family: var(--mono); font-size: 12.5px; padding: 1px 4.5px; border-radius: 4px;
  background: var(--bg-2); border: 1px solid var(--line);
}
.math-box {
  display: inline-block; font-family: var(--mono); font-weight: 700; font-size: 13px;
  padding: 1px 7px; border-radius: 5px; border: 1px solid var(--line-hi); background: var(--bg-2);
}
.code-blk {
  margin: 10px 0; border-radius: 7px; overflow: hidden;
  border: 1px solid var(--line); background: var(--code-bg); color: var(--code-fg);
}
.code-hdr {
  display: flex; justify-content: space-between; align-items: center;
  padding: 5px 10px; border-bottom: 1px solid rgba(255,255,255,0.07);
  font-family: var(--mono); font-size: 11px; color: #8f96a6;
}
.copy-code {
  background: transparent; color: #cbd5e1; border: 1px solid rgba(255,255,255,0.12);
  border-radius: 4px; padding: 2px 7px; font: inherit; cursor: pointer;
}
.copy-code:hover { background: rgba(255,255,255,0.08); }
.code-blk pre {
  margin: 0; padding: 10px 12px; overflow-x: auto;
  font-family: var(--mono); font-size: 12.3px; line-height: 1.5;
}
.sk { color: var(--syn-kw); } .ss { color: var(--syn-str); }
.sn { color: var(--syn-num); } .sc { color: var(--syn-cm); font-style: italic; }
.st { color: var(--syn-ty); }

.md table { width: 100%; border-collapse: collapse; margin: 10px 0; font-size: 12.8px; }
.md th, .md td { border: 1px solid var(--line); padding: 5px 9px; text-align: left; }
.md th { background: var(--bg-2); font-weight: 600; }

.msg-bar { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-top: 2px; }
.msg-acts { display: flex; align-items: center; gap: 2px; }
.act {
  width: 26px; height: 26px; border-radius: 5px; border: 0; background: transparent;
  color: var(--fg-3); display: grid; place-items: center; cursor: pointer;
}
.act:hover { background: var(--bg-2); color: var(--fg); }
.tele-strip {
  font-family: var(--mono); font-size: 11.2px; color: var(--fg-3);
  display: flex; flex-wrap: wrap; gap: 10px; font-variant-numeric: tabular-nums;
}
.tele-strip b { color: var(--fg-2); font-weight: 600; }

/* Disciplined Workstation Composer */
.composer-dock { padding: 8px 18px 14px; background: var(--bg); }
.composer {
  max-width: 740px; width: 100%; margin: 0 auto;
  background: var(--bg-1); border: 1px solid var(--line-hi); border-radius: 9px;
  display: flex; flex-direction: column; transition: border-color 0.14s;
}
.composer:focus-within { border-color: var(--fg-2); }
.composer textarea {
  field-sizing: content; width: 100%; height: auto;
  min-block-size: 2.3lh; max-block-size: 10lh;
  border: 0; outline: none; background: transparent; color: var(--fg);
  font: inherit; resize: vertical; padding: 11px 13px 6px;
}
.composer-foot {
  display: flex; align-items: center; gap: 6px; flex-wrap: wrap;
  padding: 6px 8px 6px 10px; border-top: 1px solid var(--line);
}
.ctl-check {
  display: inline-flex; align-items: center; gap: 5px; padding: 3px 7px;
  border-radius: 5px; font-size: 12px; color: var(--fg-2); cursor: pointer; user-select: none;
}
.ctl-check:hover { background: var(--bg-2); color: var(--fg); }
.ctl-check input { margin: 0; cursor: pointer; }
.ctl-sep { width: 1px; height: 14px; background: var(--line); margin: 0 2px; }
.ctl-sel {
  field-sizing: content; background: transparent; color: var(--fg-2); border: 1px solid transparent;
  border-radius: 5px; padding: 3px 6px; font: inherit; font-size: 12px; cursor: pointer; max-width: 200px;
}
.ctl-sel:hover { background: var(--bg-2); color: var(--fg); border-color: var(--line); }
.ctl-right { margin-left: auto; display: flex; align-items: center; gap: 8px; }
.tok-est { font-family: var(--mono); font-size: 11px; color: var(--fg-3); font-variant-numeric: tabular-nums; }
.send-btn {
  display: inline-flex; align-items: center; gap: 5px; padding: 5px 11px;
  border-radius: 6px; border: 1px solid transparent; font: inherit; font-size: 12px; font-weight: 600;
  background: var(--fg); color: var(--bg); cursor: pointer;
}
.send-btn:hover:not(:disabled) { opacity: 0.9; }
.send-btn:disabled { opacity: 0.35; cursor: not-allowed; }
.send-btn.stop { background: var(--err); color: #ffffff; }

/* Telemetry & Models Views */
.page-scroll { flex: 1; overflow-y: auto; padding: 22px 20px 32px; }
.page-col { max-width: 860px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }
.pg-title { margin: 0; font-size: 16px; font-weight: 700; letter-spacing: -0.015em; }
.pg-sub { margin: 2px 0 0; font-size: 12.5px; color: var(--fg-2); }

.kpi-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }
.kpi-box { background: var(--bg-1); border: 1px solid var(--line); border-radius: 8px; padding: 12px 13px; }
.kpi-v { font-family: var(--mono); font-size: 18px; font-weight: 700; font-variant-numeric: tabular-nums; }
.kpi-l { font-size: 11.5px; color: var(--fg-2); margin-top: 2px; }

.card { background: var(--bg-1); border: 1px solid var(--line); border-radius: 8px; padding: 14px 15px; }
.card-h {
  font-size: 12.5px; font-weight: 600; margin-bottom: 10px;
  display: flex; justify-content: space-between; align-items: center;
}
.card-h span:last-child { font-family: var(--mono); font-size: 11.5px; color: var(--fg-2); font-weight: 500; }
.layer-strip { display: flex; gap: 2px; height: 24px; align-items: stretch; }
.lbar { flex: 1; border-radius: 2px; background: var(--bg-2); border: 1px solid var(--line); min-width: 3px; }
.lbar.core { background: var(--accent); border-color: var(--accent); }
.lbar-leg { display: flex; gap: 14px; font-family: var(--mono); font-size: 11px; color: var(--fg-2); margin-top: 7px; }
.mem-bar { height: 8px; border-radius: 4px; background: var(--bg-2); overflow: hidden; display: flex; }
.mem-gpu { background: var(--accent); height: 100%; }
.mem-cpu { background: var(--fg-3); height: 100%; }

.kv-table { display: grid; grid-template-columns: 1fr 1fr; gap: 4px 24px; }
.kv { display: flex; justify-content: space-between; font-size: 12.5px; padding: 4px 0; border-bottom: 1px solid var(--line); }
.kv span:first-child { color: var(--fg-2); }
.kv span:last-child { font-family: var(--mono); font-weight: 600; }

.m-row {
  display: flex; align-items: center; justify-content: space-between; gap: 12px;
  background: var(--bg-1); border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px;
}
.m-row.active { border-color: var(--line-hi); }
.btn {
  padding: 5px 10px; border-radius: 6px; border: 1px solid var(--line);
  background: var(--bg-2); color: var(--fg); font: inherit; font-size: 12px; font-weight: 600; cursor: pointer;
}
.btn:hover { background: var(--bg-3); border-color: var(--line-hi); }
.btn.pri { background: var(--fg); color: var(--bg); border-color: transparent; }

/* Native <dialog> Settings Modal */
dialog.cfg-dlg {
  padding: 0; border: 1px solid var(--line-hi); border-radius: 10px;
  background: var(--bg-1); color: var(--fg); width: 420px; max-width: 94vw; max-height: 86vh;
  overflow: hidden; box-shadow: 0 18px 48px rgba(0,0,0,0.45);
}
dialog.cfg-dlg::backdrop { background: rgba(0,0,0,0.52); backdrop-filter: blur(2px); }
.dlg-wrap { display: flex; flex-direction: column; max-height: 86vh; }
.dlg-head {
  padding: 12px 15px; border-bottom: 1px solid var(--line);
  display: flex; justify-content: space-between; align-items: center;
}
.dlg-head h2 { margin: 0; font-size: 14px; font-weight: 700; }
.dlg-body { flex: 1; overflow-y: auto; padding: 14px 15px; display: flex; flex-direction: column; gap: 12px; }
.dlg-foot {
  padding: 10px 15px; border-top: 1px solid var(--line);
  display: flex; justify-content: space-between; align-items: center;
}
.fld { display: flex; flex-direction: column; gap: 4px; }
.fld-r { display: flex; justify-content: space-between; align-items: center; gap: 10px; font-size: 12.5px; }
.fld label { font-size: 12px; font-weight: 600; color: var(--fg-2); }
.fld input[type="number"], .fld select, .fld textarea {
  background: var(--bg); color: var(--fg); border: 1px solid var(--line);
  border-radius: 6px; padding: 6px 8px; font: inherit; font-size: 12.5px;
}
.fld input[type="range"] { width: 100%; }
.vmono { font-family: var(--mono); font-size: 11.5px; color: var(--fg); font-weight: 600; }

@media (max-width: 780px) {
  .hdr-spec, .hdr-metric { display: none; }
  .kpi-row { grid-template-columns: 1fr 1fr; }
  .kv-table { grid-template-columns: 1fr; }
  .history-drawer { position: fixed; left: 48px; top: 0; bottom: 0; z-index: 35; box-shadow: 8px 0 24px rgba(0,0,0,.35); }
}
</style>
</head>
)HTML";

    static const char * const kBody = R"HTML(<body>
<div class="shell">
  <!-- SLIM 48px RAIL -->
  <nav class="rail" aria-label="Navigation">
    <button type="button" class="rail-mark" id="newChatLogo" title="Moebix — New Chat (Ctrl+Shift+O)">
      <svg width="20" height="20" viewBox="0 0 64 64" aria-hidden="true">
        <path d="M22 10 L8 32 L22 54" fill="none" stroke="currentColor" stroke-width="6.5" stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M42 10 L56 32 L42 54" fill="none" stroke="currentColor" stroke-width="6.5" stroke-linecap="round" stroke-linejoin="round"/>
        <polygon points="32,16 39,24 32,32 25,24" fill="#2563eb"/>
        <polygon points="24,29 31,37 24,45 17,37" fill="#3b82f6"/>
        <polygon points="40,29 47,37 40,45 33,37" fill="#1d4ed8"/>
        <path d="M22 46 L42 20" stroke="#10b981" stroke-width="4.5" stroke-linecap="round"/>
      </svg>
    </button>
    <button type="button" class="rail-btn active" data-view="chat" title="Chat" aria-label="Chat">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>
    </button>
    <button type="button" class="rail-btn" id="histBtn" title="Conversations" aria-label="Conversations">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"><line x1="8" y1="6" x2="21" y2="6"/><line x1="8" y1="12" x2="21" y2="12"/><line x1="8" y1="18" x2="21" y2="18"/><circle cx="3.5" cy="6" r="1"/><circle cx="3.5" cy="12" r="1"/><circle cx="3.5" cy="18" r="1"/></svg>
    </button>
    <button type="button" class="rail-btn" data-view="tele" title="Engine Telemetry" aria-label="Engine Telemetry">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>
    </button>
    <button type="button" class="rail-btn" data-view="models" title="Models" aria-label="Models">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/></svg>
    </button>
    <div class="rail-gap"></div>
    <button type="button" class="rail-btn" id="openCfgBtn" title="Settings (Ctrl+,)" aria-label="Settings">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.85 1 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>
    </button>
  </nav>

  <!-- CONVERSATIONS DRAWER -->
  <aside class="history-drawer" id="histDrawer" hidden aria-label="Conversations">
    <div class="drawer-top">
      <span>Conversations</span>
      <button type="button" class="btn pri" id="newChatBtn" style="padding:3px 8px;font-size:11.5px">+ New</button>
    </div>
    <div class="drawer-items" id="chatList"></div>
    <div class="drawer-bot">
      <button type="button" class="btn" id="exportBtn" style="flex:1">Export JSON</button>
      <button type="button" class="btn" id="clearBtn">Clear</button>
    </div>
  </aside>

  <!-- MAIN STAGE -->
  <div class="main">
    <header class="hdr">
      <span class="hdr-brand">Moebix</span>
      <span class="hdr-slash">/</span>
      <label class="sr-only" for="modelSel">Model</label>
      <select id="modelSel" class="hdr-model" aria-label="Active model"></select>
      <span class="hdr-spec" id="hdrSpec"></span>
      <div class="hdr-right">
        <span class="status-ind"><span class="dot" id="stDot"></span><span id="stTxt">connecting</span></span>
        <span class="hdr-metric" id="hdrMetric">RK2 <b>R=2</b></span>
        <button type="button" class="ibtn theme-btn" id="themeBtn" title="Switch color scheme" aria-label="Switch color scheme">
          <span class="ic-sun" aria-hidden="true"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"/></svg></span>
          <span class="ic-moon" aria-hidden="true"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg></span>
        </button>
      </div>
    </header>

    <!-- VIEW: CHAT -->
    <section class="view view-chat empty active" id="view-chat">
      <div class="chat-scroll" id="chatScroll" aria-live="polite">
        <div class="chat-col" id="chatCol"></div>
      </div>
      <button type="button" class="jump-btn" id="jumpBtn" hidden>&darr; Latest</button>

      <div class="composer-dock">
        <div class="empty-head">
          <div class="empty-head-row">
            <h1 id="emptyModelTitle">Moebix</h1>
          </div>
          <p id="emptyModelSpec">External LoopMoE (Norm-Matched RK2) &middot; Zero Retraining &middot; Zero Weight Duplication</p>
        </div>

        <form class="composer" id="chatForm">
          <label for="promptIn" class="sr-only">Prompt</label>
          <textarea id="promptIn" placeholder="Send a prompt... (/ to focus, Enter to send, Shift+Enter newline)" rows="2"></textarea>
          <div class="composer-foot">
            <label class="ctl-check" title="Enable model thinking channel">
              <input type="checkbox" id="chkThink" checked>
              <span>Thinking</span>
            </label>
            <span class="ctl-sep"></span>
            <label class="sr-only" for="selReasonVis">Reasoning display</label>
            <select id="selReasonVis" class="ctl-sel" title="Reasoning block visibility">
              <option value="collapsed">Thought: Collapsed</option>
              <option value="expanded">Thought: Open</option>
              <option value="hidden">Thought: Hidden</option>
            </select>
            <span class="ctl-sep"></span>
            <label class="sr-only" for="selVerify">Verification mode</label>
            <select id="selVerify" class="ctl-sel" title="Verification strategy">
              <option value="off">Verify: 1-Try (RK2)</option>
              <option value="auto">Verify: Auto Multi-Branch</option>
              <option value="sc">Verify: Self-Consistency</option>
              <option value="refine">Verify: Critique-Refine</option>
            </select>
            <div class="ctl-right">
              <span class="tok-est" id="tokEst">0 tok</span>
              <button type="button" class="send-btn stop" id="stopBtn" hidden>Stop</button>
              <button type="submit" class="send-btn" id="sendBtn">Send &crarr;</button>
            </div>
          </div>
        </form>
      </div>
    </section>

    <!-- VIEW: TELEMETRY -->
    <section class="view" id="view-tele">
      <div class="page-scroll"><div class="page-col">
        <div>
          <h2 class="pg-title">Engine Telemetry</h2>
          <p class="pg-sub">Live Norm-Matched Midpoint RK2 loop schedule, scaling-law parameters, and hybrid GPU/RAM placement.</p>
        </div>
        <div class="kpi-row">
          <div class="kpi-box"><div class="kpi-v" id="tDec">--</div><div class="kpi-l">Decode tok/s</div></div>
          <div class="kpi-box"><div class="kpi-v" id="tTtft">--</div><div class="kpi-l">Prefill / TTFT</div></div>
          <div class="kpi-box"><div class="kpi-v" id="tRho">--</div><div class="kpi-l">Effective &rho;_eff</div></div>
          <div class="kpi-box"><div class="kpi-v" id="tMargin">--</div><div class="kpi-l">Mean Margin</div></div>
        </div>
        <div class="card">
          <div class="card-h"><span>Middle-Core RK2 Schedule</span><span id="tCoreLbl">--</span></div>
          <div class="layer-strip" id="layerStrip"></div>
          <div class="lbar-leg"><span>Neutral: Entry/Exit (R=1)</span><span style="color:var(--accent)">Blue: Looped Core [S..E] (RK2 R=2)</span></div>
        </div>
        <div class="card">
          <div class="card-h"><span>Memory Split (Single-Pass Weight Invariant)</span><span id="tKvType">--</span></div>
          <div class="mem-bar"><div class="mem-gpu" id="memGpu" style="width:0%"></div><div class="mem-cpu" id="memCpu" style="width:0%"></div></div>
          <div class="lbar-leg"><span id="tGpuMem">GPU --</span><span id="tCpuMem">Host RAM (CPU_REPACK) --</span></div>
        </div>
        <div class="card">
          <div class="card-h"><span>Runtime Inspection</span><span id="tVerStrat">--</span></div>
          <div class="kv-table">
            <div class="kv"><span>RK2 &beta; / RMS Norm-Match</span><span id="tBeta">0.15 / on</span></div>
            <div class="kv"><span>GPU Core Residency</span><span id="tGpuCore">--</span></div>
            <div class="kv"><span>Sparsity m / Gain g_eff</span><span id="tSpar">--</span></div>
            <div class="kv"><span>Active / Total Params</span><span id="tParams">--</span></div>
            <div class="kv"><span>Shared KV Pool</span><span id="tKv">--</span></div>
            <div class="kv"><span>Tokens (Prompt / Gen)</span><span id="tToks">--</span></div>
            <div class="kv"><span>Branches / Consensus</span><span id="tBr">--</span></div>
            <div class="kv"><span>Thinking Budget FSM</span><span id="tTrunc">--</span></div>
          </div>
        </div>
      </div></div>
    </section>

    <!-- VIEW: MODELS -->
    <section class="view" id="view-models">
      <div class="page-scroll"><div class="page-col">
        <div>
          <h2 class="pg-title">Registered Sparse MoE Models</h2>
          <p class="pg-sub">Discovered from <code>--model</code> and <code>--models-dir</code> (strict <code>n_expert &gt; 0</code> enforcement).</p>
        </div>
        <div id="modelsList" style="display:flex;flex-direction:column;gap:8px"></div>
      </div></div>
    </section>
  </div>
</div>

<!-- NATIVE LIGHT-DISMISS SETTINGS DIALOG -->
<dialog class="cfg-dlg" id="cfgDlg" closedby="any" aria-labelledby="cfgTitle">
  <div class="dlg-wrap">
    <div class="dlg-head">
      <h2 id="cfgTitle">Inference Parameters</h2>
      <button type="button" class="ibtn" id="closeCfgBtn" aria-label="Close">&times;</button>
    </div>
    <div class="dlg-body">
      <div class="fld"><label for="cSys">System Prompt</label><textarea id="cSys" rows="3" placeholder="Optional system prompt..."></textarea></div>
      <div class="fld-r">
        <div class="fld" style="flex:1"><label for="cMaxTok">Max Tokens</label><input id="cMaxTok" type="number" min="32" max="16384" step="64" value="4096"></div>
        <div class="fld" style="flex:1"><label for="cSeed">Seed</label><input id="cSeed" type="number" min="0" value="42"></div>
      </div>
      <div class="fld"><div class="fld-r"><label for="cTemp">Temperature</label><span class="vmono" id="vTemp">0.60</span></div><input id="cTemp" type="range" min="0" max="1.5" step="0.05" value="0.6"></div>
      <div class="fld"><div class="fld-r"><label for="cTopP">Top-P</label><span class="vmono" id="vTopP">0.95</span></div><input id="cTopP" type="range" min="0.1" max="1.0" step="0.01" value="0.95"></div>
      <div class="fld-r">
        <div class="fld" style="flex:1"><label for="cTopK">Top-K</label><input id="cTopK" type="number" min="0" max="200" value="40"></div>
        <div class="fld" style="flex:1"><label for="cRep">Repeat Penalty</label><input id="cRep" type="number" min="1.0" max="1.5" step="0.05" value="1.0"></div>
      </div>
      <div class="fld"><div class="fld-r"><label for="cBeta">RK2 Slope &beta;</label><span class="vmono" id="vBeta">0.15</span></div><input id="cBeta" type="range" min="0.01" max="0.50" step="0.01" value="0.15"></div>
      <div class="fld-r">
        <div class="fld" style="flex:1"><label for="cBr">Verify Branches</label><input id="cBr" type="number" min="1" max="9" value="3"></div>
        <div class="fld" style="flex:1"><label for="cDm">Decode RK2 Margin</label><input id="cDm" type="number" min="0" max="10" step="0.5" value="0.0"></div>
      </div>
      <label class="fld-r" style="cursor:pointer"><span>RK2 GPU RMS Norm-Match</span><input id="cNorm" type="checkbox" checked></label>
      <div class="fld">
        <label for="cTheme">Color Scheme</label>
        <select id="cTheme">
          <option value="system">System Default</option>
          <option value="light">Light</option>
          <option value="dark">Dark</option>
        </select>
      </div>
    </div>
    <div class="dlg-foot">
      <button type="button" class="btn" id="resetCfgBtn">Reset Defaults</button>
      <button type="button" class="btn pri" id="doneCfgBtn">Done</button>
    </div>
  </div>
</dialog>
)HTML";

    static const char * const kJs1 = R"HTML(
<script>
(() => {
  const $ = id => document.getElementById(id);
  const KEY_CHATS = "moebix_chats_v3";
  const KEY_CFG   = "moebix_cfg_v3";
  const DEF = {
    thinking: true, reasonVis: "collapsed", verifyMode: "off",
    maxTokens: 4096, temperature: 0.6, topP: 0.95, topK: 40,
    repeatPenalty: 1.0, seed: 42, rkBeta: 0.15, normMatch: true,
    verifyBranches: 3, decodeMargin: 0.0, systemPrompt: ""
  };

  let cfg = Object.assign({}, DEF);
  try { Object.assign(cfg, JSON.parse(localStorage.getItem(KEY_CFG) || "{}")); } catch (_) {}
  let chats = [];
  try { chats = JSON.parse(localStorage.getItem(KEY_CHATS) || "[]"); } catch (_) {}
  if (!Array.isArray(chats) || !chats.length) chats = [mkChat()];
  let curChatId = chats[0].id;
  let models = [];
  let serverCtx = 8192;
  let abortCtrl = null;
  let busy = false;
  let stickyScroll = true;

  function mkChat() {
    return { id: "c_" + Date.now() + "_" + Math.random().toString(36).slice(2, 6), title: "New Chat", messages: [] };
  }
  const curChat = () => chats.find(c => c.id === curChatId) || chats[0];
  const saveChats = () => { try { localStorage.setItem(KEY_CHATS, JSON.stringify(chats.slice(0, 40))); } catch (_) {} };
  const saveCfg   = () => { try { localStorage.setItem(KEY_CFG, JSON.stringify(cfg)); } catch (_) {} };

  // Theme (modern-web-guidance: color-scheme + light-dark())
  const metaScheme = document.querySelector('meta[name="color-scheme"]');
  const osDark = () => window.matchMedia("(prefers-color-scheme: dark)").matches;
  function applyScheme(stored) {
    metaScheme.content = (stored === "light" || stored === "dark") ? stored : "light dark";
    $("cTheme").value  = (stored === "light" || stored === "dark") ? stored : "system";
  }
  $("themeBtn").onclick = () => {
    let st = null; try { st = localStorage.getItem("color-scheme"); } catch (_) {}
    const sys = osDark() ? "dark" : "light";
    const cur = (st === "light" || st === "dark") ? st : sys;
    const nxt = cur === "dark" ? "light" : "dark";
    try { if (nxt === sys) localStorage.removeItem("color-scheme"); else localStorage.setItem("color-scheme", nxt); } catch (_) {}
    applyScheme(nxt === sys ? null : nxt);
  };
  $("cTheme").onchange = e => {
    const v = e.target.value;
    try { if (v === "system") localStorage.removeItem("color-scheme"); else localStorage.setItem("color-scheme", v); } catch (_) {}
    applyScheme(v === "system" ? null : v);
  };
  window.addEventListener("storage", e => { if (e.key === "color-scheme") applyScheme(e.newValue); });

  // Native <dialog closedby="any"> + Safari coordinate fallback (modern-web-guidance)
  const dlg = $("cfgDlg");
  $("openCfgBtn").onclick  = () => dlg.showModal();
  $("closeCfgBtn").onclick = () => dlg.close();
  $("doneCfgBtn").onclick  = () => dlg.close();
  if (!("closedBy" in HTMLDialogElement.prototype)) {
    dlg.addEventListener("click", e => {
      if (e.target !== dlg) return;
      const r = dlg.getBoundingClientRect();
      if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) dlg.close();
    });
  }

  // XSS-safe Markdown + lightweight zero-dependency syntax highlighter + clean math symbols
  function esc(s) {
    return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;");
  }
  function highlightCode(raw) {
    const re = /(\/\/[^\n]*|\/\*[\s\S]*?\*\/|#[^\n]*)|("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|\b(const|let|var|function|return|if|else|for|while|switch|case|break|continue|struct|class|enum|namespace|template|typename|auto|constexpr|static|inline|virtual|override|public|private|protected|void|true|false|nullptr|null|def|import|from|as|with|try|except|async|await|fn|pub|mut|match|impl|use)\b|\b(int|float|double|bool|char|size_t|uint32_t|int32_t|int64_t|uint64_t|std|string|vector|Tensor)\b|\b(\d+(?:\.\d+)?[uUlLfF]?)\b/g;
    let out = "", last = 0, m;
    while ((m = re.exec(raw)) !== null) {
      if (m.index > last) out += esc(raw.slice(last, m.index));
      const cls = m[1] ? "sc" : m[2] ? "ss" : m[3] ? "sk" : m[4] ? "st" : "sn";
      out += `<span class="${cls}">${esc(m[0])}</span>`;
      last = re.lastIndex;
    }
    if (last < raw.length) out += esc(raw.slice(last));
    return out;
  }
  function cleanMathText(s) {
    return s
      .replace(/\\[,;:!]|\\q?quad\b/g, " ")
      .replace(/\\mathbb\{?\s*Z\s*\}?/g, "\u2124").replace(/\\mathbb\{?\s*N\s*\}?/g, "\u2115")
      .replace(/\\mathbb\{?\s*R\s*\}?/g, "\u211d").replace(/\\mathbb\{?\s*Q\s*\}?/g, "\u211a")
      .replace(/\\in\b/g, "\u2208").replace(/\\notin\b/g, "\u2209").replace(/\\infty\b/g, "\u221e")
      .replace(/\\times\b/g, "\u00d7").replace(/\\cdot\b/g, "\u00b7")
      .replace(/\\le\b|\\leq\b/g, "\u2264").replace(/\\ge\b|\\geq\b/g, "\u2265")
      .replace(/\\ne\b|\\neq\b/g, "\u2260").replace(/\\pm\b/g, "\u00b1")
      .replace(/\\rightarrow\b|\\to\b/g, "\u2192")
      .replace(/\\Long(?:right|left)arrow\b|\\Rightarrow\b|\\implies\b/g, "\u21d2")
      .replace(/\\iff\b|\\Leftrightarrow\b/g, "\u21d4")
      .replace(/\\sqrt\{([^{}]+)\}/g, "\u221a($1)")
      .replace(/\\d?frac\{([^{}]+)\}\{([^{}]+)\}/g, "($1)/($2)")
      .replace(/\\text\{([^{}]+)\}/g, "$1")
      .replace(/\^\{2\}/g, "\u00b2").replace(/\^\{3\}/g, "\u00b3").replace(/\^\{([^{}]+)\}/g, "^$1")
      .replace(/\\boxed\{([^{}]+)\}/g, (_, x) => `<span class="math-box">${x.trim()}</span>`)
      .replace(/\\\(|\\\)|\\\[|\\\]/g, "");
  }
  function inlineMd(t) {
    let s = cleanMathText(esc(t));
    s = s.replace(/`([^`\n]+)`/g, '<code class="inl">$1</code>');
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
    return s;
  }
  function renderMd(raw) {
    if (!raw) return "";
    const segs = raw.split(/(```[\s\S]*?```)/g);
    let out = "";
    for (const seg of segs) {
      if (seg.startsWith("```") && seg.endsWith("```") && seg.length >= 6) {
        const inner = seg.slice(3, -3), nl = inner.indexOf("\n");
        const lang = nl >= 0 ? inner.slice(0, nl).trim() : "";
        const code = nl >= 0 ? inner.slice(nl + 1) : inner;
        out += `<div class="code-blk"><div class="code-hdr"><span>${esc(lang || "text")}</span><button type="button" class="copy-code">Copy</button></div><pre><code>${highlightCode(code)}</code></pre></div>`;
        continue;
      }
      const lines = seg.split("\n");
      let ul = false, ol = false, tbl = false;
      const fin = () => {
        if (ul) { out += "</ul>"; ul = false; }
        if (ol) { out += "</ol>"; ol = false; }
        if (tbl) { out += "</tbody></table>"; tbl = false; }
      };
      for (const ln of lines) {
        const tr = ln.trim();
        if (!tr) { fin(); continue; }
        if (/^\|.+\|$/.test(tr)) {
          if (/^\|[\s:-]+\|$/.test(tr)) continue;
          const cells = tr.slice(1, -1).split("|").map(c => c.trim());
          if (!tbl) { fin(); tbl = true; out += "<table><thead><tr>" + cells.map(c => `<th>${inlineMd(c)}</th>`).join("") + "</tr></thead><tbody>"; }
          else out += "<tr>" + cells.map(c => `<td>${inlineMd(c)}</td>`).join("") + "</tr>";
          continue;
        }
        if (tbl) { out += "</tbody></table>"; tbl = false; }
        const hm = tr.match(/^(#{1,3})\s+(.+)$/);
        if (hm) { fin(); out += `<h${hm[1].length}>${inlineMd(hm[2])}</h${hm[1].length}>`; continue; }
        if (tr.startsWith("> ")) { fin(); out += `<blockquote>${inlineMd(tr.slice(2))}</blockquote>`; continue; }
        const um = tr.match(/^[-*]\s+(.+)$/);
        if (um) { if (ol) { out += "</ol>"; ol = false; } if (!ul) { out += "<ul>"; ul = true; } out += `<li>${inlineMd(um[1])}</li>`; continue; }
        const om = tr.match(/^\d+\.\s+(.+)$/);
        if (om) { if (ul) { out += "</ul>"; ul = false; } if (!ol) { out += "<ol>"; ol = true; } out += `<li>${inlineMd(om[1])}</li>`; continue; }
        fin(); out += `<p>${inlineMd(ln)}</p>`;
      }
      fin();
    }
    return out;
  }

  // Universal MoE Thinking Channel Parser
  function splitReasoning(raw) {
    if (!raw) return { thought: "", answer: "", inThought: false };
    const s = raw.replace(/<\|return\|>|<turn\|>|<\|im_end\|>/g, "");
    const pairs = [
      { o: "<|channel|>analysis<|message|>", c: "<|channel|>final<|message|>" },
      { o: "<|channel|>analysis",            c: "<|channel|>final<|message|>" },
      { o: "<|channel>thought",              c: "<channel|>" },
      { o: "<think>",                        c: "</think>" },
      { o: "[THINK]",                        c: "[/THINK]" },
      { o: "<thought>",                      c: "</thought>" }
    ];
    for (const p of pairs) {
      const oi = s.indexOf(p.o), ci = s.lastIndexOf(p.c);
      if (ci !== -1) {
        const ts = oi !== -1 && oi < ci ? oi + p.o.length : 0;
        return {
          thought: s.slice(ts, ci).replace(/<\|end\|><\|start\|>assistant/g, "").replace(/<\|end\|>/g, "").trim(),
          answer:  s.slice(ci + p.c.length).replace(/<\|end\|>/g, "").trim(),
          inThought: false
        };
      }
      if (oi !== -1) {
        return {
          thought: s.slice(oi + p.o.length).replace(/<\|end\|><\|start\|>assistant/g, "").replace(/<\|end\|>/g, "").trim(),
          answer: "", inThought: true
        };
      }
    }
    return { thought: "", answer: s.replace(/<\|end\|>/g, "").trim(), inThought: false };
  }
)HTML";

    static const char * const kJs2 = R"HTML(
  const ICO_COPY  = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>';
  const ICO_REGEN = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>';
  const ICO_EDIT  = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>';

  function updateModelHeader() {
    const m = models.find(x => x.id === $("modelSel").value) || models[0];
    if (!m) return;
    const el = m.ext_loop || {};
    const s = Math.floor(0.33 * (el.n_layer || 24)), e = Math.floor(0.67 * (el.n_layer || 24)) - 1;
    $("hdrSpec").textContent = `${el.arch || "moe"} \u00b7 ${el.n_layer || "?"}L \u00b7 ${el.n_expert || "?"}E`;
    $("emptyModelTitle").textContent = m.id;
    $("emptyModelSpec").textContent  = `${el.arch || "moe"} \u00b7 ${el.n_layer || "?"} layers \u00b7 ${el.n_expert || "?"} experts \u00b7 Norm-Matched RK2 [${s}..${e}] \u03b2=${Number(cfg.rkBeta).toFixed(2)}`;
  }

  function renderLayerStrip(t) {
    const strip = $("layerStrip"); strip.innerHTML = "";
    const m = models.find(x => x.id === $("modelSel").value) || models[0];
    const nL = m?.ext_loop?.n_layer || (t ? Math.max(t.loop_end + 8, 24) : 24);
    const s = t ? t.loop_start : Math.floor(0.33 * nL);
    const e = t ? t.loop_end   : Math.floor(0.67 * nL) - 1;
    $("tCoreLbl").textContent = `Core [${s}..${e}] / ${nL}L (R=${t ? t.loop_repeats : 2})`;
    for (let i = 0; i < nL; i++) {
      const b = document.createElement("div");
      b.className = "lbar" + (i >= s && i <= e ? " core" : "");
      b.title = `Layer ${i}` + (i >= s && i <= e ? " (RK2 Looped Core)" : " (Single Pass)");
      strip.appendChild(b);
    }
  }

  function updateTelemetry(t, ttftMs) {
    if (!t) return;
    const tps = Number(t.decode_tok_s || 0).toFixed(1);
    const ls = Number(t.loop_start || 0), le = Number(t.loop_end || 0), rho = Number(t.rho_eff || 1).toFixed(2);
    $("hdrMetric").innerHTML = `<b>${tps}</b> t/s &middot; RK2 <b>[${ls}..${le}]</b> &middot; &rho; <b>${rho}&times;</b>`;
    $("tDec").textContent    = t.decode_tok_s > 0 ? tps : "--";
    $("tTtft").textContent   = t.prefill_ms > 0 ? `${(t.prefill_ms/1000).toFixed(2)}s` : (ttftMs ? `${(ttftMs/1000).toFixed(2)}s` : "--");
    $("tRho").textContent    = t.rho_eff > 0 ? t.rho_eff.toFixed(3) + "x" : "--";
    $("tMargin").textContent = t.tokens_decode > 0 ? t.mean_margin.toFixed(2) : "--";
    $("tBeta").textContent   = `${Number(t.loop_rk_beta||0.15).toFixed(2)} / ${t.loop_rk_norm_match ? "on" : "off"}`;
    const coreN = Math.max(0, t.loop_end - t.loop_start + 1);
    $("tGpuCore").textContent = `${t.gpu_loop_layers}/${coreN} GPU`;
    $("tSpar").textContent    = t.sparsity_m > 0 ? `${t.sparsity_m.toFixed(4)} / +${t.law_gain_geff.toFixed(3)}` : "--";
    $("tParams").textContent  = t.n_params_total > 0 ? `${(t.n_params_active/1e9).toFixed(2)}B / ${(t.n_params_total/1e9).toFixed(2)}B` : "--";
    $("tKvType").textContent  = (t.kv_dtype || "f16").toUpperCase();
    const g = (t.gpu_weight_bytes||0)/1048576, c = (t.cpu_weight_bytes||0)/1048576, tot = Math.max(1, g + c);
    $("memGpu").style.width = ((g/tot)*100).toFixed(1) + "%";
    $("memCpu").style.width = ((c/tot)*100).toFixed(1) + "%";
    $("tGpuMem").textContent = `GPU ${(g/1024).toFixed(2)} GiB`;
    $("tCpuMem").textContent = `Host RAM ${(c/1024).toFixed(2)} GiB`;
    $("tKv").textContent     = `${((t.kv_bytes||0)/1048576).toFixed(0)} MiB (${t.gpu_kv_slots}/${t.virtual_kv_slots} GPU)`;
    $("tToks").textContent   = `${t.tokens_prompt} / ${t.tokens_decode}`;
    $("tVerStrat").textContent = t.verify_strategy || "none";
    $("tBr").textContent     = `${t.verify_branches||1} / ${(t.verify_consensus??1).toFixed(2)}`;
    $("tTrunc").textContent  = t.thought_truncated ? "Auto-closed" : "Clean";
    renderLayerStrip(t);
  }

  function formatTele(t, ttftMs) {
    if (!t) return "";
    const parts = [
      `<b>${Number(t.decode_tok_s||0).toFixed(1)}</b> tok/s`,
      `<b>${Number(t.tokens_decode||0)}</b> gen`,
      `<b>${Number(t.tokens_prompt||0)}</b> prompt`,
      `prefill <b>${(Number(t.prefill_ms || ttftMs || 0)/1000).toFixed(2)}s</b>`,
      `RK2 <b>[${Number(t.loop_start||0)}..${Number(t.loop_end||0)}]</b> &rho;=${Number(t.rho_eff||1).toFixed(2)}&times;`
    ];
    if (t.verify_triggered) parts.push(`verified <b>${Number(t.verify_branches||1)}x</b> (${Math.round(Number(t.verify_consensus||1)*100)}%)`);
    return parts.map(p => `<span>${p}</span>`).join("");
  }

  // Build ONE message DOM node (supports incremental patching without destroying DOM!)
  function createMessageNode(msg, idx, isLast) {
    const art = document.createElement("article");
    art.className = "msg " + msg.role;
    art.dataset.idx = idx;
    if (msg.role === "user") {
      art.innerHTML = `<div class="u-bubble">${esc(msg.content)}</div>
        <div class="u-acts">
          <button type="button" class="act" data-act="edit" title="Edit &amp; fork">${ICO_EDIT}</button>
          <button type="button" class="act" data-act="copy" title="Copy">${ICO_COPY}</button>
        </div>`;
      return { art };
    }
    const details = document.createElement("details");
    details.className = "reason";
    details.hidden = true;
    const summary = document.createElement("summary");
    const rLbl = document.createElement("span"); rLbl.className = "r-lbl";
    const rMeta = document.createElement("span"); rMeta.className = "r-meta";
    const rTag = document.createElement("span"); rTag.className = "r-tag"; rTag.hidden = true;
    summary.append(rLbl, rMeta, rTag);
    const rBody = document.createElement("div"); rBody.className = "reason-body";
    details.append(summary, rBody);

    let userToggled = false;
    summary.addEventListener("click", () => { userToggled = true; });

    const md = document.createElement("div"); md.className = "md";
    const bar = document.createElement("div"); bar.className = "msg-bar";
    const acts = document.createElement("div"); acts.className = "msg-acts";
    acts.innerHTML = `<button type="button" class="act" data-act="copy" title="Copy answer">${ICO_COPY}</button>` +
                     `<button type="button" class="act" data-act="regen" title="Regenerate"${isLast ? "" : " hidden"}>${ICO_REGEN}</button>`;
    const tele = document.createElement("div"); tele.className = "tele-strip";
    bar.append(acts, tele);
    art.append(details, md, bar);

    const refs = {
      art, details, rLbl, rMeta, rTag, rBody, md, tele,
      regenBtn: acts.querySelector('[data-act="regen"]'),
      get userToggled() { return userToggled; }
    };
    patchAssistantNode(refs, msg, isLast);
    return refs;
  }

  function patchAssistantNode(refs, msg, isLast) {
    const parsed = splitReasoning(msg.content || "");
    const showR = !!parsed.thought && cfg.reasonVis !== "hidden";
    refs.details.hidden = !showR;
    if (showR) {
      refs.rLbl.textContent = (msg.streaming && parsed.inThought) ? "Reasoning..." : "Reasoning";
      const dur = msg.reasonSec ? `${msg.reasonSec.toFixed(1)}s \u00b7 ` : "";
      refs.rMeta.textContent = `${dur}${parsed.thought.length} chars`;
      if (msg.tele?.verify_triggered) {
        refs.rTag.hidden = false;
        refs.rTag.textContent = `verified ${msg.tele.verify_branches}x`;
      } else {
        refs.rTag.hidden = true;
      }
      refs.rBody.textContent = parsed.thought;
      if (!refs.userToggled) {
        if (cfg.reasonVis === "expanded") refs.details.open = true;
        else if (msg.streaming && parsed.inThought) refs.details.open = true;
        else refs.details.open = false;
      }
    }
    if (parsed.answer) {
      refs.md.innerHTML = renderMd(parsed.answer);
    } else if (msg.streaming && !showR) {
      refs.md.innerHTML = '<span style="color:var(--fg-3);font-family:var(--mono);font-size:12px">Prefilling RK2...</span>';
    } else {
      refs.md.innerHTML = "";
    }
    refs.regenBtn.hidden = !(isLast && !msg.streaming);
    refs.tele.innerHTML = formatTele(msg.tele, msg.ttftMs);
  }

  function rebuildChat() {
    const chat = curChat();
    const view = $("view-chat");
    const col  = $("chatCol");
    col.innerHTML = "";
    view.classList.toggle("empty", chat.messages.length === 0);
    chat.messages.forEach((m, i) => {
      const refs = createMessageNode(m, i, i === chat.messages.length - 1);
      col.appendChild(refs.art);
    });
    stickyScroll = true;
    scrollToBottom(true);
  }

  function scrollToBottom(force) {
    const sc = $("chatScroll");
    if (force || stickyScroll) sc.scrollTop = sc.scrollHeight;
  }
  $("chatScroll").addEventListener("scroll", () => {
    const sc = $("chatScroll");
    const nearBot = (sc.scrollHeight - sc.scrollTop - sc.clientHeight) < 72;
    stickyScroll = nearBot;
    $("jumpBtn").hidden = nearBot;
  });
  $("jumpBtn").onclick = () => { stickyScroll = true; scrollToBottom(true); $("jumpBtn").hidden = true; };
)HTML";

    static const char * const kJs3 = R"HTML(
  function syncControls() {
    $("chkThink").checked   = !!cfg.thinking;
    $("selReasonVis").value = cfg.reasonVis;
    $("selVerify").value    = cfg.verifyMode;
    $("cSys").value         = cfg.systemPrompt || "";
    $("cMaxTok").value      = cfg.maxTokens;
    $("cSeed").value        = cfg.seed;
    $("cTemp").value        = cfg.temperature; $("vTemp").textContent = Number(cfg.temperature).toFixed(2);
    $("cTopP").value        = cfg.topP;        $("vTopP").textContent = Number(cfg.topP).toFixed(2);
    $("cTopK").value        = cfg.topK;
    $("cRep").value         = cfg.repeatPenalty;
    $("cBeta").value        = cfg.rkBeta;      $("vBeta").textContent = Number(cfg.rkBeta).toFixed(2);
    $("cBr").value          = cfg.verifyBranches;
    $("cDm").value          = cfg.decodeMargin;
    $("cNorm").checked      = !!cfg.normMatch;
    updateModelHeader();
  }

  function renderChatList() {
    const list = $("chatList"); list.innerHTML = "";
    for (const c of chats) {
      const row = document.createElement("div");
      row.className = "chat-item" + (c.id === curChatId ? " active" : "");
      const t = document.createElement("span"); t.className = "chat-item-t"; t.textContent = c.title || "New Chat";
      const x = document.createElement("button"); x.type = "button"; x.className = "chat-item-x"; x.textContent = "\u00d7";
      x.setAttribute("aria-label", "Delete conversation");
      x.onclick = e => {
        e.stopPropagation();
        chats = chats.filter(z => z.id !== c.id);
        if (!chats.length) chats = [mkChat()];
        if (curChatId === c.id) curChatId = chats[0].id;
        saveChats(); renderChatList(); rebuildChat();
      };
      row.onclick = () => { if (busy) return; curChatId = c.id; switchView("chat"); renderChatList(); rebuildChat(); };
      row.append(t, x); list.appendChild(row);
    }
  }

  function renderModelsList() {
    const box = $("modelsList"); box.innerHTML = "";
    const cur = $("modelSel").value;
    for (const m of models) {
      const el = m.ext_loop || {};
      const gib = ((el.file_bytes || 0) / 1073741824).toFixed(2);
      const row = document.createElement("div");
      row.className = "m-row" + (m.id === cur ? " active" : "");
      row.innerHTML = `<div><div style="font-weight:600;font-size:13.5px">${esc(m.id)}</div><div style="font-family:var(--mono);font-size:11.5px;color:var(--fg-2);margin-top:2px">${esc(el.arch||"moe")} &middot; ${el.n_layer||"?"}L &middot; ${el.n_expert||"?"}E &middot; ${gib} GiB &middot; ${el.fits_ram ? "fits RAM" : "tight"}</div></div>`;
      const b = document.createElement("button");
      b.type = "button"; b.className = m.id === cur ? "btn pri" : "btn";
      b.textContent = m.id === cur ? "Active" : "Select";
      b.onclick = () => { $("modelSel").value = m.id; updateModelHeader(); renderLayerStrip(null); renderModelsList(); switchView("chat"); };
      row.appendChild(b); box.appendChild(row);
    }
  }

  function setStatus(cls, txt) { $("stDot").className = "dot " + cls; $("stTxt").textContent = txt; }

  $("chatCol").addEventListener("click", async e => {
    const cc = e.target.closest(".copy-code");
    if (cc) {
      const code = cc.closest(".code-blk")?.querySelector("code")?.textContent || "";
      try { await navigator.clipboard.writeText(code); cc.textContent = "Copied"; setTimeout(() => cc.textContent = "Copy", 1100); } catch (_) {}
      return;
    }
    const act = e.target.closest(".act");
    if (!act || busy) return;
    const idx = Number(act.closest("article.msg")?.dataset.idx);
    const chat = curChat(), msg = chat.messages[idx];
    if (!msg) return;
    if (act.dataset.act === "copy") {
      const txt = msg.role === "assistant" ? (splitReasoning(msg.content).answer || msg.content) : msg.content;
      try { await navigator.clipboard.writeText(txt); } catch (_) {}
    } else if (act.dataset.act === "regen") {
      chat.messages.pop(); rebuildChat(); streamTurn();
    } else if (act.dataset.act === "edit") {
      $("promptIn").value = msg.content;
      updateTokEst();
      chat.messages = chat.messages.slice(0, idx);
      saveChats(); rebuildChat(); $("promptIn").focus();
    }
  });

  async function streamTurn() {
    if (busy) return;
    const chat = curChat(), model = $("modelSel").value;
    if (!model) return;
    busy = true;
    $("sendBtn").hidden = true; $("stopBtn").hidden = false;
    setStatus("busy", "prefill");
    abortCtrl = new AbortController();

    const apiMsgs = [];
    if (cfg.systemPrompt && cfg.systemPrompt.trim()) apiMsgs.push({ role: "system", content: cfg.systemPrompt.trim() });
    for (const m of chat.messages) {
      apiMsgs.push({ role: m.role, content: m.role === "assistant" ? (splitReasoning(m.content).answer || m.content) : m.content });
    }

    const aMsg = { role: "assistant", content: "", model, tele: null, streaming: true, ttftMs: 0, reasonSec: 0 };
    chat.messages.push(aMsg);
    $("view-chat").classList.remove("empty");
    const col = $("chatCol");
    // Hide regen button on previous assistant message if any
    col.querySelectorAll('[data-act="regen"]').forEach(b => b.hidden = true);
    const refs = createMessageNode(aMsg, chat.messages.length - 1, true);
    col.appendChild(refs.art);
    stickyScroll = true;
    scrollToBottom(true);

    const tStart = performance.now();
    let tFirst = 0, tReasonEnd = 0;

    try {
      const resp = await fetch("/v1/chat/completions", {
        method: "POST", headers: { "Content-Type": "application/json" },
        signal: abortCtrl.signal,
        body: JSON.stringify({
          model, messages: apiMsgs, stream: true,
          max_tokens: Number(cfg.maxTokens), temperature: Number(cfg.temperature),
          top_p: Number(cfg.topP), top_k: Number(cfg.topK),
          repeat_penalty: Number(cfg.repeatPenalty), seed: Number(cfg.seed),
          enable_thinking: !!cfg.thinking, verify_mode: cfg.verifyMode,
          verify_branches: Number(cfg.verifyBranches),
          loop_mode: "rk2", loop_rk_beta: Number(cfg.rkBeta),
          loop_rk_norm_match: !!cfg.normMatch, decode_rk2_margin: Number(cfg.decodeMargin)
        })
      });
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      const reader = resp.body.getReader(), dec = new TextDecoder();
      let buf = "", raf = false;
      const paint = () => {
        if (raf) return;
        raf = true;
        requestAnimationFrame(() => {
          raf = false;
          patchAssistantNode(refs, aMsg, true);
          scrollToBottom(false);
        });
      };

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const lines = buf.split("\n"); buf = lines.pop() || "";
        for (const rl of lines) {
          const l = rl.trim();
          if (!l.startsWith("data:")) continue;
          const d = l.slice(5).trim();
          if (d === "[DONE]") continue;
          try {
            const j = JSON.parse(d);
            if (j.error) aMsg.content += "\n\n**Error:** " + j.error;
            const piece = j.choices?.[0]?.delta?.content;
            if (typeof piece === "string" && piece.length) {
              if (!tFirst) {
                tFirst = performance.now();
                aMsg.ttftMs = tFirst - tStart;
                setStatus("busy", "decoding");
              }
              aMsg.content += piece;
              const sp = splitReasoning(aMsg.content);
              if (sp.thought && sp.inThought) aMsg.reasonSec = (performance.now() - tFirst) / 1000;
              else if (sp.thought && !tReasonEnd) { tReasonEnd = performance.now(); aMsg.reasonSec = (tReasonEnd - tFirst) / 1000; }
            }
            if (typeof j.verified_content === "string" && j.verified_content.length) aMsg.content = j.verified_content;
            if (j.ext_loop) { aMsg.tele = j.ext_loop; updateTelemetry(j.ext_loop, aMsg.ttftMs); }
            paint();
          } catch (_) {}
        }
      }
    } catch (err) {
      if (err.name !== "AbortError") aMsg.content += "\n\n**Request failed:** " + (err.message || err);
    } finally {
      aMsg.streaming = false; busy = false; abortCtrl = null;
      $("sendBtn").hidden = false; $("stopBtn").hidden = true;
      setStatus("ok", "ready");
      patchAssistantNode(refs, aMsg, true);
      saveChats(); renderChatList(); scrollToBottom(false);
    }
  }

  // Composer token estimate + IME-safe Enter-to-submit
  function updateTokEst() {
    const len = $("promptIn").value.trim().length;
    const est = len ? Math.max(1, Math.ceil(len / 4)) : 0;
    $("tokEst").textContent = est ? `~${est} / ${serverCtx}` : `0 / ${serverCtx}`;
  }
  $("promptIn").addEventListener("input", updateTokEst);
  $("promptIn").addEventListener("keydown", e => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (e.isComposing || e.keyCode === 229) return;
      $("chatForm").requestSubmit();
    }
  });
  $("chatForm").addEventListener("submit", e => {
    e.preventDefault();
    const txt = $("promptIn").value.trim();
    if (!txt || busy) return;
    const chat = curChat();
    const wasEmpty = chat.messages.length === 0;
    if (wasEmpty) chat.title = txt.slice(0, 46);
    const uMsg = { role: "user", content: txt };
    chat.messages.push(uMsg);
    $("promptIn").value = ""; updateTokEst();
    saveChats(); renderChatList();
    if (wasEmpty) rebuildChat();
    else {
      const refs = createMessageNode(uMsg, chat.messages.length - 1, false);
      $("chatCol").appendChild(refs.art);
    }
    streamTurn();
  });
  $("stopBtn").onclick = () => { if (abortCtrl) abortCtrl.abort(); };

  // Navigation & Keyboard Shortcuts
  function switchView(name) {
    document.querySelectorAll(".view").forEach(v => v.classList.remove("active"));
    $("view-" + name).classList.add("active");
    document.querySelectorAll(".rail-btn[data-view]").forEach(b => b.classList.toggle("active", b.dataset.view === name));
    if (name === "models") renderModelsList();
  }
  document.querySelectorAll(".rail-btn[data-view]").forEach(b => b.onclick = () => switchView(b.dataset.view));
  $("histBtn").onclick = () => {
    const d = $("histDrawer"); d.hidden = !d.hidden;
    $("histBtn").classList.toggle("active", !d.hidden);
  };
  const newChat = () => {
    if (busy) return;
    const c = mkChat(); chats.unshift(c); curChatId = c.id;
    saveChats(); renderChatList(); switchView("chat"); rebuildChat(); $("promptIn").focus();
  };
  $("newChatBtn").onclick  = newChat;
  $("newChatLogo").onclick = newChat;
  $("clearBtn").onclick = () => { if (busy) return; chats = [mkChat()]; curChatId = chats[0].id; saveChats(); renderChatList(); rebuildChat(); };
  $("exportBtn").onclick = () => {
    const blob = new Blob([JSON.stringify(curChat(), null, 2)], { type: "application/json" });
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "moebix-chat.json"; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };

  document.addEventListener("keydown", e => {
    if ((e.ctrlKey || e.metaKey) && e.key === ",") { e.preventDefault(); if (!dlg.open) dlg.showModal(); else dlg.close(); }
    else if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === "o") { e.preventDefault(); newChat(); }
    else if (e.key === "/" && !dlg.open && document.activeElement.tagName !== "TEXTAREA" && document.activeElement.tagName !== "INPUT") { e.preventDefault(); switchView("chat"); $("promptIn").focus(); }
    else if (e.key === "Escape" && !dlg.open && busy && abortCtrl) { abortCtrl.abort(); }
  });

  // Controls Binding
  $("modelSel").onchange = () => { updateModelHeader(); renderLayerStrip(null); };
  $("chkThink").onchange = e => { cfg.thinking = e.target.checked; saveCfg(); };
  $("selReasonVis").onchange = e => { cfg.reasonVis = e.target.value; saveCfg(); rebuildChat(); };
  $("selVerify").onchange = e => { cfg.verifyMode = e.target.value; saveCfg(); };
  const bind = (id, key, fn) => $(id).addEventListener("input", e => { cfg[key] = fn(e.target); saveCfg(); syncControls(); });
  bind("cSys", "systemPrompt", el => el.value);
  bind("cMaxTok", "maxTokens", el => Math.max(32, Number(el.value) || 2048));
  bind("cSeed", "seed", el => Number(el.value));
  bind("cTemp", "temperature", el => Number(el.value));
  bind("cTopP", "topP", el => Number(el.value));
  bind("cTopK", "topK", el => Number(el.value));
  bind("cRep", "repeatPenalty", el => Number(el.value));
  bind("cBeta", "rkBeta", el => Number(el.value));
  bind("cBr", "verifyBranches", el => Math.min(9, Math.max(1, Number(el.value) || 3)));
  bind("cDm", "decodeMargin", el => Math.max(0, Number(el.value) || 0));
  bind("cNorm", "normMatch", el => el.checked);
  $("resetCfgBtn").onclick = () => { cfg = Object.assign({}, DEF); saveCfg(); syncControls(); rebuildChat(); };

  async function init() {
    let st = null; try { st = localStorage.getItem("color-scheme"); } catch (_) {}
    applyScheme(st);
    syncControls();
    renderChatList();
    try {
      const [hr, mr] = await Promise.all([fetch("/health"), fetch("/v1/models")]);
      const h = await hr.json(), m = await mr.json();
      setStatus(h.status === "ok" ? "ok" : "err", h.status === "ok" ? "ready" : "offline");
      if (h.default_ctx_size > 0) serverCtx = h.default_ctx_size;
      models = m.data || [];
      const sel = $("modelSel"); sel.innerHTML = "";
      for (const item of models) {
        const opt = document.createElement("option"); opt.value = item.id; opt.textContent = item.id;
        sel.appendChild(opt);
      }
      if (h.default_model) {
        const found = models.find(x => x.id === h.default_model || h.default_model.includes(x.id));
        if (found) sel.value = found.id;
      }
      if (!localStorage.getItem(KEY_CFG)) {
        if (typeof h.default_thinking === "boolean") cfg.thinking = h.default_thinking;
        if (h.default_verify_mode) cfg.verifyMode = h.default_verify_mode;
        syncControls();
      }
      updateModelHeader();
      renderLayerStrip(null);
    } catch (_) {
      setStatus("err", "offline");
    }
    updateTokEst();
    rebuildChat();
    $("promptIn").focus();
  }
  init();
})();
</script>
</body>
</html>)HTML";

    static const std::string kFull =
        std::string(kCss1) + kCss2 + kBody + kJs1 + kJs2 + kJs3;
    return kFull;
}

} // namespace ext_loop
