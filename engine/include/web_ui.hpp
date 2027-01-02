// Copyright (c) 2027 Rishap Raj Chaudhary
// SPDX-License-Identifier: MIT
// web_ui.hpp -- Embedded zero-dependency Moebix Studio Web UI (Retro-Vintage x macOS Vibrancy).
// Split into MSVC C2026-safe (<16 KB) 7-bit-ASCII raw string chunks.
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
<title>Moebix Studio</title>
<style>
:root {
  color-scheme: light dark;
  --in-oklab: ;
  --bg:         light-dark(#f2ece2, #121110);
  --bg-deep:    light-dark(#e9e1d4, #0d0c0b);
  --bg-elev:    light-dark(#faf6ef, #1b1917);
  --bg-soft:    light-dark(#ebe3d6, #23201d);
  --bg-hover:   light-dark(#e2d9c9, #2b2824);
  --glass:      light-dark(rgba(245, 240, 231, 0.76), rgba(24, 22, 20, 0.74));
  --glass-hi:   light-dark(rgba(252, 248, 242, 0.88), rgba(33, 30, 27, 0.84));
  --glass-pill: light-dark(rgba(255, 252, 247, 0.90), rgba(30, 28, 25, 0.84));
  --line:       light-dark(rgba(62, 50, 36, 0.13), rgba(244, 233, 212, 0.095));
  --line-hi:    light-dark(rgba(62, 50, 36, 0.25), rgba(244, 233, 212, 0.19));
  --spec:       light-dark(rgba(255, 255, 255, 0.85), rgba(255, 248, 234, 0.065));
  --fg:         light-dark(#1d1a16, #f2ece1);
  --fg-2:       light-dark(#595044, #aaa091);
  --fg-3:       light-dark(#817667, #7a7164);
  --brass:      light-dark(#b05816, #dfa055);
  --brass-hi:   light-dark(#924610, #ebb46e);
  --brass-bg:   light-dark(rgba(176, 88, 22, 0.11), rgba(223, 160, 85, 0.14));
  --sage:       light-dark(#2a7652, #66b58b);
  --sage-bg:    light-dark(rgba(42, 118, 82, 0.12), rgba(102, 181, 139, 0.14));
  --crimson:    light-dark(#b83232, #e0655f);
  --sh-sm:      light-dark(0 1px 2px rgba(45,34,20,0.06), 0 1px 2px rgba(0,0,0,0.35));
  --sh-md:      light-dark(0 10px 28px rgba(45,34,20,0.09), 0 14px 36px rgba(0,0,0,0.42));
  --sh-lg:      light-dark(0 18px 48px rgba(45,34,20,0.14), 0 24px 60px rgba(0,0,0,0.60));
  --serif:      "Iowan Old Style", "New York", Georgia, "Times New Roman", serif;
  --sans:       -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", system-ui, sans-serif;
  --mono:       "SF Mono", "Cascadia Code", "JetBrains Mono", Consolas, ui-monospace, monospace;
  --side-w:     262px;
  --hdr-h:      48px;
}
:root:has(> head > meta[name="color-scheme"][content="dark"])  { color-scheme: dark; }
:root:has(> head > meta[name="color-scheme"][content="light"]) { color-scheme: light; }
@supports (background: linear-gradient(in oklab, white, black)) {
  :root { --in-oklab: in oklab; }
}

* { box-sizing: border-box; }
[hidden] { display: none !important; }
html, body { height: 100%; margin: 0; overflow: hidden; }
body {
  font-family: var(--sans);
  font-size: 14px;
  line-height: 1.56;
  color: var(--fg);
  background-color: var(--bg);
  background-image:
    radial-gradient(ellipse 68% 48% at 64% 8%, light-dark(rgba(196, 132, 62, 0.11), rgba(223, 160, 85, 0.085)), transparent 70%),
    radial-gradient(ellipse 52% 45% at 18% 92%, light-dark(rgba(62, 118, 92, 0.07), rgba(102, 181, 139, 0.055)), transparent 68%),
    radial-gradient(circle, light-dark(rgba(60, 48, 34, 0.065), rgba(244, 232, 210, 0.04)) 0.75px, transparent 0.75px);
  background-size: 100% 100%, 100% 100%, 24px 24px;
  -webkit-font-smoothing: antialiased;
  accent-color: var(--brass);
}

::-webkit-scrollbar { width: 7px; height: 7px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--line-hi); border-radius: 99px; }
::-webkit-scrollbar-thumb:hover { background: var(--fg-3); }
:focus-visible { outline: 2px solid var(--brass); outline-offset: 2px; }
.sr-only {
  position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px;
  overflow: hidden; clip: rect(0,0,0,0); white-space: nowrap; border: 0;
}

.app { display: flex; height: 100dvh; width: 100vw; overflow: hidden; }

/* macOS Vibrancy Collapsible Sidebar */
.side {
  width: var(--side-w); flex-shrink: 0; height: 100%;
  background: var(--glass);
  backdrop-filter: blur(24px) saturate(145%);
  -webkit-backdrop-filter: blur(24px) saturate(145%);
  border-right: 1px solid var(--line);
  box-shadow: inset -1px 0 0 var(--spec);
  display: flex; flex-direction: column;
  transition: margin-left 0.2s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.18s ease;
  z-index: 20;
}
.app.side-closed .side { margin-left: calc(var(--side-w) * -1); opacity: 0; pointer-events: none; }

.side-top {
  height: var(--hdr-h); padding: 0 12px 0 14px; flex-shrink: 0;
  display: flex; align-items: center; gap: 8px;
}
.brand-mark {
  width: 24px; height: 24px; border-radius: 7px; flex-shrink: 0;
  background: linear-gradient(145deg var(--in-oklab), var(--bg-elev), var(--bg-soft));
  border: 1px solid var(--line-hi);
  box-shadow: var(--sh-sm), inset 0 1px 0 var(--spec);
  display: grid; place-items: center; color: var(--brass);
}
.brand-name {
  font-family: var(--serif); font-size: 16.5px; font-weight: 700;
  letter-spacing: -0.015em; color: var(--fg);
}
.brand-ver {
  font-family: var(--mono); font-size: 10px; font-weight: 600;
  color: var(--brass); background: var(--brass-bg);
  border: 1px solid color-mix(in oklab, var(--brass) 28%, transparent);
  padding: 1px 6px; border-radius: 99px;
}
.side-top .ibtn { margin-left: auto; }

.side-actions { padding: 4px 10px 8px; display: flex; flex-direction: column; gap: 6px; flex-shrink: 0; }
.new-btn {
  width: 100%; height: 34px; padding: 0 11px; border-radius: 9px;
  border: 1px solid var(--line-hi);
  background: var(--glass-hi);
  box-shadow: var(--sh-sm), inset 0 1px 0 var(--spec);
  color: var(--fg); font: inherit; font-size: 12.8px; font-weight: 500;
  display: flex; align-items: center; gap: 8px; cursor: pointer;
  transition: background 0.12s, border-color 0.12s, transform 0.08s;
}
.new-btn:hover { background: var(--bg-hover); border-color: color-mix(in oklab, var(--brass) 40%, var(--line-hi)); }
.new-btn:active { transform: translateY(0.5px); }
.new-btn kbd {
  margin-left: auto; font-family: var(--mono); font-size: 10px; color: var(--fg-3);
  border: 1px solid var(--line); border-radius: 4px; padding: 0 4px; line-height: 1.5;
}

.search-wrap {
  position: relative; display: flex; align-items: center;
}
.search-wrap svg { position: absolute; left: 10px; color: var(--fg-3); pointer-events: none; }
.search-in {
  width: 100%; height: 31px; padding: 0 10px 0 30px; border-radius: 8px;
  border: 1px solid var(--line); background: color-mix(in oklab, var(--bg-deep) 70%, transparent);
  color: var(--fg); font: inherit; font-size: 12.5px; outline: none;
  transition: border-color 0.12s, background 0.12s;
}
.search-in::placeholder { color: var(--fg-3); }
.search-in:focus { border-color: var(--brass); background: var(--bg-elev); }

.side-scroll { flex: 1; overflow-y: auto; padding: 2px 8px 10px; display: flex; flex-direction: column; gap: 12px; }
.nav-sec { display: flex; flex-direction: column; gap: 2px; }
.sec-lbl {
  font-family: var(--mono); font-size: 10px; font-weight: 600;
  text-transform: uppercase; letter-spacing: 0.08em; color: var(--fg-3);
  padding: 2px 8px 4px; display: flex; align-items: center; justify-content: space-between;
}
.nav-row {
  width: 100%; padding: 6px 9px; border-radius: 8px; border: 1px solid transparent;
  background: transparent; color: var(--fg-2); font: inherit; font-size: 12.8px;
  display: flex; align-items: center; gap: 8px; cursor: pointer; text-align: left;
  transition: background 0.1s, color 0.1s, border-color 0.1s;
}
.nav-row:hover { background: var(--bg-hover); color: var(--fg); }
.nav-row.active {
  background: var(--glass-hi); color: var(--fg); font-weight: 500;
  border-color: var(--line); box-shadow: var(--sh-sm), inset 0 1px 0 var(--spec);
}
.nav-row .ico { width: 15px; height: 15px; flex-shrink: 0; color: var(--fg-3); }
.nav-row.active .ico { color: var(--brass); }
.nav-row .pill-cnt {
  margin-left: auto; font-family: var(--mono); font-size: 10.5px; color: var(--fg-3);
  background: var(--bg-soft); padding: 0 6px; border-radius: 99px;
}

.chat-item {
  display: flex; align-items: center; gap: 6px; padding: 6px 8px; border-radius: 8px;
  border: 1px solid transparent; cursor: pointer; color: var(--fg-2); font-size: 12.6px;
}
.chat-item:hover { background: var(--bg-hover); color: var(--fg); }
.chat-item.active {
  background: var(--glass-hi); color: var(--fg); font-weight: 500;
  border-color: var(--line); box-shadow: var(--sh-sm), inset 0 1px 0 var(--spec);
}
.chat-item .ctitle { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.chat-item .cacts { display: none; align-items: center; gap: 2px; }
.chat-item:hover .cacts, .chat-item.active .cacts { display: flex; }
.cact {
  width: 20px; height: 20px; border-radius: 5px; border: 0; background: transparent;
  color: var(--fg-3); cursor: pointer; display: grid; place-items: center; padding: 0;
}
.cact:hover { background: var(--bg-soft); color: var(--fg); }
.cact.pinned { color: var(--brass); }
.cact.del:hover { color: var(--crimson); }

.side-foot {
  padding: 9px 10px; border-top: 1px solid var(--line); flex-shrink: 0;
  display: flex; align-items: center; gap: 6px;
}
.status-chip {
  flex: 1; min-width: 0; display: flex; align-items: center; gap: 7px;
  padding: 5px 9px; border-radius: 8px;
  background: color-mix(in oklab, var(--bg-elev) 75%, transparent);
  border: 1px solid var(--line);
  font-family: var(--mono); font-size: 11px; color: var(--fg-2);
}
.sdot { width: 7px; height: 7px; border-radius: 50%; background: var(--fg-3); flex-shrink: 0; }
.sdot.ok   { background: var(--sage); box-shadow: 0 0 0 2px var(--sage-bg); }
.sdot.busy { background: var(--brass); animation: pulse 1.1s infinite; }
.sdot.err  { background: var(--crimson); }
@keyframes pulse { 50% { opacity: 0.35; } }
.status-txt { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

.ibtn {
  width: 30px; height: 30px; border-radius: 8px; border: 1px solid transparent;
  background: transparent; color: var(--fg-2); cursor: pointer;
  display: grid; place-items: center; flex-shrink: 0;
  transition: background 0.1s, color 0.1s, border-color 0.1s;
}
.ibtn:hover { background: var(--bg-hover); color: var(--fg); border-color: var(--line); }
)HTML";

    static const char * const kCss2 = R"HTML(
/* Main Studio Workspace */
.main { flex: 1; min-width: 0; height: 100%; display: flex; flex-direction: column; position: relative; }

.topbar {
  height: var(--hdr-h); padding: 0 16px; flex-shrink: 0;
  display: flex; align-items: center; gap: 10px;
  background: color-mix(in oklab, var(--glass) 60%, transparent);
  backdrop-filter: blur(18px) saturate(135%);
  -webkit-backdrop-filter: blur(18px) saturate(135%);
  border-bottom: 1px solid var(--line);
}
.top-left { display: flex; align-items: center; gap: 8px; min-width: 0; }
.top-title {
  font-size: 13.5px; font-weight: 600; color: var(--fg);
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 340px;
}
.mode-tag {
  font-family: var(--mono); font-size: 10.5px; color: var(--brass);
  background: var(--brass-bg); border: 1px solid color-mix(in oklab, var(--brass) 28%, transparent);
  padding: 2px 7px; border-radius: 99px; white-space: nowrap;
}
.top-right { margin-left: auto; display: flex; align-items: center; gap: 8px; }
.hdr-tele {
  font-family: var(--mono); font-size: 11px; color: var(--fg-2);
  background: var(--glass-hi); border: 1px solid var(--line);
  padding: 3px 9px; border-radius: 99px; white-space: nowrap;
  font-variant-numeric: tabular-nums; box-shadow: inset 0 1px 0 var(--spec);
}
.hdr-tele b { color: var(--fg); font-weight: 600; }

/* Views */
.view { display: none; flex: 1; min-height: 0; flex-direction: column; }
.view.active { display: flex; }

/* Chat Stage */
.view-chat { position: relative; }
.view-chat.empty .chat-scroll, .view-chat.empty .jump-btn { display: none; }
.view-chat.empty { justify-content: center; align-items: center; padding: 24px 18px 54px; }
.view-chat.empty .composer-wrap { width: 100%; max-width: 760px; padding: 0; background: transparent; border: 0; }
.view-chat:not(.empty) .hero { display: none; }
.view-chat:not(.empty) .suggest-list { display: none; }

.hero {
  text-align: center; margin-bottom: 24px;
  display: flex; flex-direction: column; align-items: center; gap: 8px;
}
.hero-badge {
  display: inline-flex; align-items: center; gap: 10px;
}
.hero-ico {
  width: 34px; height: 34px; border-radius: 10px;
  background: linear-gradient(145deg var(--in-oklab), var(--bg-elev), var(--bg-soft));
  border: 1px solid var(--line-hi); color: var(--brass);
  box-shadow: var(--sh-sm), inset 0 1px 0 var(--spec);
  display: grid; place-items: center;
}
.hero h1 {
  margin: 0; font-family: var(--serif); font-size: 30px; font-weight: 600;
  letter-spacing: -0.02em; color: var(--fg); line-height: 1.15;
}
.hero-sub {
  margin: 0; font-family: var(--mono); font-size: 12px; color: var(--fg-2);
  display: flex; align-items: center; gap: 8px; flex-wrap: wrap; justify-content: center;
}
.hero-sub .chip {
  background: var(--glass-hi); border: 1px solid var(--line);
  padding: 2px 8px; border-radius: 99px; box-shadow: inset 0 1px 0 var(--spec);
}
.hero-sub .chip.accent { color: var(--brass); border-color: color-mix(in oklab, var(--brass) 30%, transparent); background: var(--brass-bg); }

/* Chat Stream */
.chat-scroll { flex: 1; overflow-y: auto; padding: 26px 20px 28px; scroll-behavior: smooth; }
.chat-col { max-width: 780px; margin: 0 auto; display: flex; flex-direction: column; gap: 24px; }

.jump-btn {
  position: absolute; left: 50%; bottom: 132px; transform: translateX(-50%);
  padding: 5px 13px; border-radius: 99px; border: 1px solid var(--line-hi);
  background: var(--glass-hi); backdrop-filter: blur(18px);
  color: var(--fg); font: inherit; font-size: 12px; font-weight: 500; cursor: pointer;
  box-shadow: var(--sh-md), inset 0 1px 0 var(--spec); z-index: 12;
}
.jump-btn:hover { border-color: var(--brass); }

.msg { display: flex; flex-direction: column; gap: 8px; }
.msg.user { align-items: flex-end; }
.u-bubble {
  max-width: 82%; padding: 11px 16px; border-radius: 18px 18px 4px 18px;
  background: var(--glass-hi);
  backdrop-filter: blur(16px) saturate(135%);
  border: 1px solid var(--line-hi);
  box-shadow: var(--sh-sm), inset 0 1px 0 var(--spec);
  white-space: pre-wrap; word-break: break-word; font-size: 14px;
}
.u-acts { display: flex; gap: 2px; opacity: 0; transition: opacity 0.12s; }
.msg.user:hover .u-acts { opacity: 1; }

.msg.assistant { align-items: stretch; }
.a-head {
  display: flex; align-items: center; gap: 8px;
  font-family: var(--mono); font-size: 11px; color: var(--fg-3);
}
.a-dot { width: 18px; height: 18px; border-radius: 6px; background: var(--brass-bg); color: var(--brass); display: grid; place-items: center; border: 1px solid color-mix(in oklab, var(--brass) 26%, transparent); }

/* Frosted Collapsible Reasoning Disclosure */
details.reason {
  border: 1px solid var(--line); border-radius: 12px;
  background: color-mix(in oklab, var(--glass) 78%, transparent);
  backdrop-filter: blur(14px);
  box-shadow: inset 0 1px 0 var(--spec);
  overflow: hidden;
}
details.reason > summary {
  list-style: none; padding: 8px 13px; cursor: pointer; user-select: none;
  display: flex; align-items: center; gap: 8px;
  font-size: 12.5px; color: var(--fg-2); font-weight: 500;
}
details.reason > summary::-webkit-details-marker { display: none; }
details.reason > summary::before {
  content: ""; width: 6px; height: 6px;
  border-right: 1.5px solid var(--brass); border-bottom: 1.5px solid var(--brass);
  transform: rotate(-45deg); transition: transform 0.16s ease; margin-right: 2px; flex-shrink: 0;
}
details.reason[open] > summary::before { transform: rotate(45deg); }
details.reason > summary:hover { color: var(--fg); background: color-mix(in oklab, var(--bg-hover) 55%, transparent); }
.r-meta { font-family: var(--mono); font-size: 11px; color: var(--fg-3); font-variant-numeric: tabular-nums; }
.r-tag {
  margin-left: auto; font-family: var(--mono); font-size: 10.5px;
  padding: 1px 7px; border-radius: 99px; background: var(--sage-bg); color: var(--sage);
}
.reason-body {
  padding: 10px 14px 12px; border-top: 1px solid var(--line);
  font-family: var(--mono); font-size: 12.2px; line-height: 1.62;
  color: var(--fg-2); white-space: pre-wrap; word-break: break-word;
  max-height: 300px; overflow-y: auto;
}

/* Markdown & Code Typography */
.md { font-size: 14.4px; line-height: 1.68; word-break: break-word; color: var(--fg); }
.md > :first-child { margin-top: 0; }
.md > :last-child { margin-bottom: 0; }
.md p { margin: 0 0 8px; }
.md h1, .md h2, .md h3 { font-family: var(--serif); margin: 16px 0 8px; font-weight: 600; letter-spacing: -0.01em; }
.md h1 { font-size: 20px; } .md h2 { font-size: 17.5px; } .md h3 { font-size: 15.5px; }
.md ul, .md ol { margin: 0 0 11px; padding-left: 22px; }
.md li { margin: 4px 0; }
.md blockquote {
  margin: 10px 0; padding: 6px 14px; border-left: 2.5px solid var(--brass);
  background: var(--brass-bg); border-radius: 0 8px 8px 0; color: var(--fg-2);
}
.md code.inl {
  font-family: var(--mono); font-size: 12.6px;
  background: var(--bg-soft); border: 1px solid var(--line);
  padding: 1px 6px; border-radius: 5px;
}
.md .math-box {
  display: inline-block; padding: 1px 9px; border-radius: 7px;
  border: 1px solid color-mix(in oklab, var(--brass) 45%, var(--line));
  background: var(--brass-bg); color: var(--fg); font-family: var(--mono); font-weight: 600;
}
.code-blk {
  margin: 12px 0; border-radius: 10px; border: 1px solid var(--line-hi);
  background: light-dark(#1c1a17, #151412); color: #efe8dc;
  overflow: hidden; box-shadow: var(--sh-sm);
}
.code-hdr {
  display: flex; align-items: center; justify-content: space-between;
  padding: 6px 12px; background: rgba(255,248,235,0.04); border-bottom: 1px solid rgba(255,248,235,0.08);
  font-family: var(--mono); font-size: 11px; color: #a59b8c;
}
.copy-code {
  border: 1px solid rgba(255,248,235,0.14); background: transparent; color: #dfd6c8;
  border-radius: 5px; padding: 2px 8px; font: inherit; font-size: 11px; cursor: pointer;
}
.copy-code:hover { background: rgba(255,248,235,0.09); }
.code-blk pre { margin: 0; padding: 12px 14px; overflow-x: auto; font-family: var(--mono); font-size: 12.6px; line-height: 1.56; }
.sk { color: #dfa055; } .ss { color: #7ec49b; } .sc { color: #7d7466; font-style: italic; } .sn { color: #e2b87a; } .st { color: #c79ad8; }
.md table { border-collapse: collapse; margin: 10px 0; font-size: 13px; width: 100%; }
.md th, .md td { border: 1px solid var(--line); padding: 6px 10px; text-align: left; }
.md th { background: var(--bg-soft); font-weight: 600; }

.msg-bar { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-top: 2px; }
.msg-acts { display: flex; align-items: center; gap: 2px; }
.act {
  width: 27px; height: 27px; border-radius: 7px; border: 0; background: transparent;
  color: var(--fg-3); display: grid; place-items: center; cursor: pointer;
}
.act:hover { background: var(--bg-hover); color: var(--fg); }
.tele-strip {
  font-family: var(--mono); font-size: 11.2px; color: var(--fg-3);
  display: flex; flex-wrap: wrap; gap: 10px; font-variant-numeric: tabular-nums;
}
.tele-strip b { color: var(--fg-2); font-weight: 600; }
)HTML";

    static const char * const kCss3 = R"HTML(
/* Gemini-Style Elevated Frosted Glass Pill Composer */
.composer-wrap {
  padding: 10px 20px 18px; flex-shrink: 0;
  background: linear-gradient(to top var(--in-oklab), var(--bg) 68%, transparent);
}
.composer-box { max-width: 760px; width: 100%; margin: 0 auto; display: flex; flex-direction: column; gap: 10px; }

.composer {
  background: var(--glass-pill);
  backdrop-filter: blur(26px) saturate(150%);
  -webkit-backdrop-filter: blur(26px) saturate(150%);
  border: 1px solid var(--line-hi);
  border-radius: 22px;
  box-shadow: var(--sh-md), inset 0 1px 0 var(--spec);
  display: flex; flex-direction: column;
  transition: border-color 0.16s, box-shadow 0.16s;
}
.composer:focus-within {
  border-color: color-mix(in oklab, var(--brass) 58%, var(--line-hi));
  box-shadow: var(--sh-lg), 0 0 0 3px var(--brass-bg), inset 0 1px 0 var(--spec);
}

.att-strip {
  display: flex; flex-wrap: wrap; gap: 6px; padding: 10px 14px 0;
}
.att-chip {
  display: inline-flex; align-items: center; gap: 6px; padding: 3px 9px;
  border-radius: 99px; background: var(--brass-bg);
  border: 1px solid color-mix(in oklab, var(--brass) 32%, transparent);
  font-family: var(--mono); font-size: 11px; color: var(--fg);
}
.att-chip button {
  border: 0; background: transparent; color: var(--fg-2); cursor: pointer;
  padding: 0 2px; font-size: 13px; line-height: 1;
}
.att-chip button:hover { color: var(--crimson); }

.composer textarea {
  field-sizing: content; width: 100%; height: auto;
  min-block-size: 2.3lh; max-block-size: 9lh;
  border: 0; outline: none; background: transparent; color: var(--fg);
  font: inherit; font-size: 14.5px; resize: none; padding: 14px 18px 6px;
}
.composer textarea::placeholder { color: var(--fg-3); }

.comp-bar {
  display: flex; align-items: center; gap: 5px; flex-wrap: wrap;
  padding: 6px 10px 9px 12px;
}
.pill-btn {
  height: 30px; padding: 0 10px; border-radius: 99px;
  border: 1px solid transparent; background: transparent;
  color: var(--fg-2); font: inherit; font-size: 12px; font-weight: 500;
  display: inline-flex; align-items: center; gap: 5px; cursor: pointer;
  transition: background 0.12s, color 0.12s, border-color 0.12s;
}
.pill-btn:hover { background: var(--bg-hover); color: var(--fg); border-color: var(--line); }
.pill-btn.on {
  background: var(--brass-bg); color: var(--brass);
  border-color: color-mix(in oklab, var(--brass) 34%, transparent);
}
.pill-btn.ico-only { width: 30px; padding: 0; justify-content: center; }

.comp-right { margin-left: auto; display: flex; align-items: center; gap: 6px; }
.model-trigger {
  height: 30px; padding: 0 11px; border-radius: 99px;
  border: 1px solid var(--line); background: color-mix(in oklab, var(--bg-elev) 70%, transparent);
  color: var(--fg); font-family: var(--mono); font-size: 11.5px; font-weight: 500;
  display: inline-flex; align-items: center; gap: 6px; cursor: pointer;
  max-width: 220px; transition: border-color 0.12s, background 0.12s;
}
.model-trigger span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.model-trigger:hover { border-color: var(--brass); background: var(--bg-hover); }

.tok-est { font-family: var(--mono); font-size: 10.8px; color: var(--fg-3); font-variant-numeric: tabular-nums; padding: 0 2px; }
.send-btn {
  width: 34px; height: 34px; border-radius: 50%; border: 0;
  background: var(--fg); color: var(--bg);
  display: grid; place-items: center; cursor: pointer; flex-shrink: 0;
  box-shadow: var(--sh-sm); transition: transform 0.1s, opacity 0.12s, background 0.12s;
}
.send-btn:hover:not(:disabled) { opacity: 0.9; transform: scale(1.03); }
.send-btn:disabled { opacity: 0.35; cursor: not-allowed; }
.send-btn.stop { background: var(--crimson); color: #ffffff; }

/* Subtle Gemini-Style Borderless Suggested Prompts (Empty State Only) */
.suggest-list {
  max-width: 580px; width: 100%; margin: 14px auto 0;
  display: flex; flex-direction: column; gap: 2px;
}
.sug-hdr {
  font-family: var(--mono); font-size: 11px; color: var(--fg-3);
  padding: 0 12px 6px; display: flex; align-items: center; gap: 6px;
}
.sug-item {
  width: 100%; padding: 9px 12px; border-radius: 11px;
  border: 1px solid transparent; background: transparent;
  text-align: left; cursor: pointer; display: flex; flex-direction: column; gap: 1px;
  transition: background 0.12s, border-color 0.12s;
}
.sug-item:hover { background: var(--glass); border-color: var(--line); }
.sug-t { font-size: 13.4px; font-weight: 500; color: var(--fg); }
.sug-d { font-size: 12px; color: var(--fg-3); }

/* Native Popover Model Picker with CSS Anchor Positioning + Fallback */
#modelPop[popover] {
  padding: 0; width: 320px; max-width: 92vw;
  border: 1px solid var(--line-hi); border-radius: 14px;
  background: var(--glass-hi);
  backdrop-filter: blur(28px) saturate(160%);
  -webkit-backdrop-filter: blur(28px) saturate(160%);
  color: var(--fg); box-shadow: var(--sh-lg), inset 0 1px 0 var(--spec);
  overflow: hidden;
}
@supports (position-area: block-end) {
  #modelPop[popover] {
    inset: auto; margin: 8px 0;
    position-area: block-end span-inline-start;
    position-try-fallbacks: flip-block, flip-inline, flip-block flip-inline;
  }
}
.pop-search {
  padding: 10px 11px; border-bottom: 1px solid var(--line);
  display: flex; align-items: center; gap: 8px;
}
.pop-search input {
  width: 100%; border: 0; outline: none; background: transparent;
  color: var(--fg); font: inherit; font-size: 12.8px;
}
.pop-list { max-height: 260px; overflow-y: auto; padding: 6px; display: flex; flex-direction: column; gap: 2px; }
.pop-item {
  width: 100%; padding: 8px 10px; border-radius: 9px; border: 1px solid transparent;
  background: transparent; color: var(--fg); text-align: left; cursor: pointer;
  display: flex; align-items: center; justify-content: space-between; gap: 10px;
}
.pop-item:hover { background: var(--bg-hover); }
.pop-item.active { background: var(--brass-bg); border-color: color-mix(in oklab, var(--brass) 35%, transparent); }
.pop-name { font-family: var(--mono); font-size: 12px; font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.pop-meta { font-family: var(--mono); font-size: 10.5px; color: var(--fg-3); }
.pop-foot {
  padding: 7px 12px; border-top: 1px solid var(--line);
  font-family: var(--mono); font-size: 10.5px; color: var(--fg-3);
  display: flex; justify-content: space-between;
}

/* Notes & Telemetry Views */
.page-scroll { flex: 1; overflow-y: auto; padding: 24px 22px 34px; }
.page-col { max-width: 880px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }
.pg-head { display: flex; align-items: flex-end; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
.pg-title { margin: 0; font-family: var(--serif); font-size: 24px; font-weight: 600; letter-spacing: -0.015em; }
.pg-sub { margin: 3px 0 0; font-size: 12.8px; color: var(--fg-2); }

.notes-grid { display: grid; grid-template-columns: 240px 1fr; gap: 14px; min-height: 460px; }
.card {
  background: var(--glass); backdrop-filter: blur(20px) saturate(140%);
  border: 1px solid var(--line); border-radius: 14px; padding: 15px 16px;
  box-shadow: var(--sh-sm), inset 0 1px 0 var(--spec);
}
.note-list { display: flex; flex-direction: column; gap: 4px; }
.note-item {
  padding: 8px 10px; border-radius: 9px; border: 1px solid transparent;
  background: transparent; text-align: left; cursor: pointer; color: var(--fg-2);
}
.note-item:hover { background: var(--bg-hover); color: var(--fg); }
.note-item.active { background: var(--brass-bg); color: var(--fg); border-color: color-mix(in oklab, var(--brass) 32%, transparent); }
.note-item b { display: block; font-size: 12.8px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.note-item span { font-family: var(--mono); font-size: 10.5px; color: var(--fg-3); }
.note-ed { display: flex; flex-direction: column; gap: 10px; }
.note-title {
  width: 100%; border: 0; border-bottom: 1px solid var(--line); padding: 4px 0 8px;
  background: transparent; color: var(--fg); font-family: var(--serif); font-size: 20px; font-weight: 600; outline: none;
}
.note-body {
  width: 100%; flex: 1; min-height: 330px; border: 0; outline: none; resize: vertical;
  background: transparent; color: var(--fg); font-family: var(--mono); font-size: 12.8px; line-height: 1.65;
}

.kpi-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
.kpi-box {
  background: var(--glass); backdrop-filter: blur(18px);
  border: 1px solid var(--line); border-radius: 14px; padding: 14px 15px;
  box-shadow: var(--sh-sm), inset 0 1px 0 var(--spec);
}
.kpi-v { font-family: var(--mono); font-size: 20px; font-weight: 700; font-variant-numeric: tabular-nums; color: var(--fg); }
.kpi-l { font-size: 11.8px; color: var(--fg-2); margin-top: 3px; }
.card-h {
  font-size: 13px; font-weight: 600; margin-bottom: 11px;
  display: flex; justify-content: space-between; align-items: center;
}
.card-h span:last-child { font-family: var(--mono); font-size: 11.5px; color: var(--brass); font-weight: 600; }
.layer-strip { display: flex; gap: 3px; height: 28px; align-items: stretch; }
.lbar { flex: 1; border-radius: 4px; background: var(--bg-soft); border: 1px solid var(--line); min-width: 4px; }
.lbar.core { background: linear-gradient(180deg var(--in-oklab), var(--brass-hi), var(--brass)); border-color: var(--brass); }
.lbar-leg { display: flex; gap: 16px; font-family: var(--mono); font-size: 11px; color: var(--fg-2); margin-top: 8px; flex-wrap: wrap; }
.mem-bar { height: 10px; border-radius: 99px; background: var(--bg-soft); overflow: hidden; display: flex; border: 1px solid var(--line); }
.mem-gpu { background: var(--brass); height: 100%; }
.mem-cpu { background: var(--fg-3); height: 100%; }
.kv-table { display: grid; grid-template-columns: 1fr 1fr; gap: 5px 26px; }
.kv { display: flex; justify-content: space-between; font-size: 12.6px; padding: 5px 0; border-bottom: 1px solid var(--line); }
.kv span:first-child { color: var(--fg-2); }
.kv span:last-child { font-family: var(--mono); font-weight: 600; }

.btn {
  padding: 6px 12px; border-radius: 9px; border: 1px solid var(--line-hi);
  background: var(--glass-hi); color: var(--fg); font: inherit; font-size: 12.2px; font-weight: 500;
  cursor: pointer; display: inline-flex; align-items: center; gap: 6px;
  box-shadow: var(--sh-sm), inset 0 1px 0 var(--spec);
}
.btn:hover { background: var(--bg-hover); border-color: var(--brass); }
.btn.pri { background: var(--fg); color: var(--bg); border-color: transparent; }
.btn.pri:hover { opacity: 0.9; }
.btn.danger:hover { color: var(--crimson); border-color: var(--crimson); }

/* Native Light-Dismiss Settings Dialog */
dialog.cfg-dlg {
  padding: 0; border: 1px solid var(--line-hi); border-radius: 16px;
  background: var(--glass-hi); backdrop-filter: blur(28px) saturate(160%);
  -webkit-backdrop-filter: blur(28px) saturate(160%);
  color: var(--fg); width: 440px; max-width: 94vw; max-height: 86vh;
  overflow: hidden; box-shadow: var(--sh-lg), inset 0 1px 0 var(--spec);
}
dialog.cfg-dlg::backdrop { background: rgba(12, 11, 10, 0.56); backdrop-filter: blur(4px); }
.dlg-wrap { display: flex; flex-direction: column; max-height: 86vh; }
.dlg-head {
  padding: 13px 16px; border-bottom: 1px solid var(--line);
  display: flex; justify-content: space-between; align-items: center;
}
.dlg-head h2 { margin: 0; font-family: var(--serif); font-size: 17px; font-weight: 600; }
.dlg-body { padding: 14px 16px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px; }
.fld { display: flex; flex-direction: column; gap: 5px; font-size: 12.2px; color: var(--fg-2); }
.fld-r { display: flex; align-items: center; justify-content: space-between; gap: 10px; }
.fld input[type="number"], .fld select, .fld textarea {
  width: 100%; background: var(--bg-elev); color: var(--fg);
  border: 1px solid var(--line-hi); border-radius: 8px;
  padding: 6px 9px; font: inherit; font-size: 12.6px; outline: none;
}
.fld input:focus, .fld select:focus, .fld textarea:focus { border-color: var(--brass); }
.fld input[type="range"] { width: 100%; cursor: pointer; }
.vmono { font-family: var(--mono); color: var(--fg); font-weight: 600; font-variant-numeric: tabular-nums; }
.dlg-foot {
  padding: 11px 16px; border-top: 1px solid var(--line);
  display: flex; justify-content: space-between; align-items: center;
}

@media (max-width: 820px) {
  .side { position: fixed; left: 0; top: 0; bottom: 0; box-shadow: var(--sh-lg); }
  .kpi-row { grid-template-columns: repeat(2, 1fr); }
  .kv-table, .notes-grid { grid-template-columns: 1fr; }
}
@media (forced-colors: active) {
  .side, .composer, .card, dialog.cfg-dlg, #modelPop[popover] {
    background: Canvas; color: CanvasText; border: 1px solid CanvasText; backdrop-filter: none;
  }
}
</style>
</head>
)HTML";

    static const char * const kBody = R"HTML(
<body>
<div class="app" id="appShell">
  <!-- MACOS VIBRANCY SIDEBAR -->
  <aside class="side" id="sidebar" aria-label="Workspace">
    <div class="side-top">
      <div class="brand-mark" aria-hidden="true">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
          <path d="M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3z"/>
          <path d="M7.5 12c0-2 1.6-3.2 4.5 0 2.9 3.2 4.5 2 4.5 0s-1.6-3.2-4.5 0c-2.9 3.2-4.5 2-4.5 0z"/>
        </svg>
      </div>
      <span class="brand-name">Moebix</span>
      <span class="brand-ver">RK2</span>
      <button type="button" class="ibtn" id="btnHideSide" title="Toggle sidebar (Ctrl+B)" aria-label="Collapse sidebar">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"><rect x="3" y="4" width="18" height="16" rx="2"/><line x1="9" y1="4" x2="9" y2="20"/></svg>
      </button>
    </div>

    <div class="side-actions">
      <button type="button" class="new-btn" id="btnNewChat">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>
        <span>New Chat</span>
        <kbd>Ctrl+Shift+O</kbd>
      </button>
      <div class="search-wrap">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><line x1="20" y1="20" x2="16.65" y2="16.65"/></svg>
        <input id="sideSearch" class="search-in" type="search" placeholder="Search chats &amp; notes..." aria-label="Search chats and notes">
      </div>
    </div>

    <div class="side-scroll">
      <nav class="nav-sec" aria-label="Views">
        <button type="button" class="nav-row active" data-view="chat">
          <svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>
          <span>Chat</span>
        </button>
        <button type="button" class="nav-row" data-view="notes">
          <svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="8" y1="13" x2="16" y2="13"/><line x1="8" y1="17" x2="13" y2="17"/></svg>
          <span>Notes</span>
          <span class="pill-cnt" id="notesCnt">0</span>
        </button>
        <button type="button" class="nav-row" data-view="tele">
          <svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>
          <span>Engine &amp; RK2</span>
        </button>
      </nav>

      <div class="nav-sec">
        <div class="sec-lbl"><span>Presets</span></div>
        <button type="button" class="nav-row preset-btn" data-preset="general">
          <svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><circle cx="12" cy="12" r="9"/><path d="M8 12h8M12 8v8"/></svg>
          <span>General Reasoning</span>
        </button>
        <button type="button" class="nav-row preset-btn" data-preset="code">
          <svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg>
          <span>Code Architect</span>
        </button>
        <button type="button" class="nav-row preset-btn" data-preset="math">
          <svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"><path d="M4 19h16M7 15l5-10 5 10"/></svg>
          <span>Math &amp; Proof (Auto)</span>
        </button>
        <button type="button" class="nav-row preset-btn" data-preset="concise">
          <svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"><line x1="4" y1="7" x2="20" y2="7"/><line x1="4" y1="12" x2="15" y2="12"/><line x1="4" y1="17" x2="11" y2="17"/></svg>
          <span>Concise Analyst</span>
        </button>
      </div>

      <div class="nav-sec" id="pinnedSec" hidden>
        <div class="sec-lbl"><span>Pinned</span></div>
        <div id="pinnedList"></div>
      </div>

      <div class="nav-sec">
        <div class="sec-lbl"><span>Chats</span></div>
        <div id="recentList"></div>
      </div>
    </div>

    <div class="side-foot">
      <div class="status-chip" title="Moebix Engine Status">
        <span class="sdot" id="sDot"></span>
        <span class="status-txt" id="sTxt">connecting...</span>
      </div>
      <button type="button" class="ibtn" id="btnTheme" title="Toggle light / dark theme" aria-label="Toggle color scheme">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"/></svg>
      </button>
      <button type="button" class="ibtn" id="btnSettings" title="Parameters &amp; Settings (Ctrl+,)" aria-label="Settings">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33h.09a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82v.09a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>
      </button>
    </div>
  </aside>

  <!-- MAIN WORKSPACE -->
  <main class="main">
    <header class="topbar">
      <div class="top-left">
        <button type="button" class="ibtn" id="btnShowSide" title="Show sidebar (Ctrl+B)" aria-label="Expand sidebar" hidden>
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"><rect x="3" y="4" width="18" height="16" rx="2"/><line x1="9" y1="4" x2="9" y2="20"/></svg>
        </button>
        <span class="top-title" id="topTitle">New Chat</span>
        <span class="mode-tag" id="topPreset" hidden></span>
      </div>
      <div class="top-right">
        <span class="hdr-tele" id="hdrTele">RK2 <b>R=2</b></span>
        <button type="button" class="ibtn" id="btnExport" title="Export chat to Markdown" aria-label="Export chat">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
        </button>
      </div>
    </header>

    <!-- VIEW: CHAT -->
)HTML";

    static const char * const kBody2 = R"HTML(
    <section class="view view-chat empty active" id="view-chat">
      <div class="chat-scroll" id="chatScroll" aria-live="polite">
        <div class="chat-col" id="chatCol"></div>
      </div>
      <button type="button" class="jump-btn" id="jumpBtn" hidden>&darr; Latest</button>

      <div class="composer-wrap">
        <div class="hero">
          <div class="hero-badge">
            <div class="hero-ico" aria-hidden="true">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3z"/>
                <path d="M7.5 12c0-2 1.6-3.2 4.5 0 2.9 3.2 4.5 2 4.5 0s-1.6-3.2-4.5 0c-2.9 3.2-4.5 2-4.5 0z"/>
              </svg>
            </div>
            <h1 id="heroModel">Moebix</h1>
          </div>
          <p class="hero-sub" id="heroSpec">
            <span class="chip accent">External LoopMoE &middot; RK2 R=2</span>
            <span class="chip">Zero Retraining</span>
            <span class="chip">Single-Pass VRAM</span>
          </p>
        </div>

        <div class="composer-box">
          <form class="composer" id="chatForm">
            <div class="att-strip" id="attStrip" hidden></div>
            <label for="promptIn" class="sr-only">Message Moebix</label>
            <textarea id="promptIn" placeholder="How can I help you today?" rows="1"></textarea>
            <div class="comp-bar">
              <input type="file" id="fileIn" hidden multiple accept=".txt,.md,.py,.c,.cpp,.cc,.h,.hpp,.js,.ts,.tsx,.json,.yaml,.yml,.csv,.rs,.go,.sh,.sql,.html,.css,.cmake">
              <button type="button" class="pill-btn ico-only" id="btnAttach" title="Attach text or code file (&le;512 KiB)" aria-label="Attach file">
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/></svg>
              </button>
              <button type="button" class="pill-btn on" id="btnThink" title="Toggle model reasoning channel">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M9.5 2A2.5 2.5 0 0 1 12 4.5v15a2.5 2.5 0 0 1-4.96.44 2.5 2.5 0 0 1-2.96-3.08 3 3 0 0 1-.34-5.58 2.5 2.5 0 0 1 1.32-4.24 2.5 2.5 0 0 1 4.44-1.54"/><path d="M14.5 2A2.5 2.5 0 0 0 12 4.5v15a2.5 2.5 0 0 0 4.96.44 2.5 2.5 0 0 0 2.96-3.08 3 3 0 0 0 .34-5.58 2.5 2.5 0 0 0-1.32-4.24 2.5 2.5 0 0 0-4.44-1.54"/></svg>
                <span id="lblThink">Thinking</span>
              </button>
              <button type="button" class="pill-btn" id="btnReasonVis" title="Cycle reasoning visibility (Collapsed / Open / Hidden)">
                <span id="lblReasonVis">Thought: Collapsed</span>
              </button>
              <button type="button" class="pill-btn" id="btnVerify" title="Cycle verification mode (1-Try RK2 / Auto / SC / Refine)">
                <span id="lblVerify">1-Try RK2</span>
              </button>

              <div class="comp-right">
                <button type="button" class="model-trigger" id="modelBtn" popovertarget="modelPop" title="Switch Sparse MoE model">
                  <span id="modelBtnLbl">Loading...</span>
                  <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><polyline points="6 9 12 15 18 9"/></svg>
                </button>
                <button type="button" class="pill-btn ico-only" id="btnQuickCfg" title="Inference parameters (Ctrl+,)" aria-label="Parameters">
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"><line x1="4" y1="7" x2="20" y2="7"/><circle cx="9" cy="7" r="2" fill="currentColor"/><line x1="4" y1="12" x2="20" y2="12"/><circle cx="15" cy="12" r="2" fill="currentColor"/><line x1="4" y1="17" x2="20" y2="17"/><circle cx="11" cy="17" r="2" fill="currentColor"/></svg>
                </button>
                <span class="tok-est" id="tokEst">0 / 8192</span>
                <button type="button" class="send-btn stop" id="stopBtn" title="Stop generation (Esc)" aria-label="Stop" hidden>
                  <svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><rect x="5" y="5" width="14" height="14" rx="2"/></svg>
                </button>
                <button type="submit" class="send-btn" id="sendBtn" title="Send (Enter)" aria-label="Send">
                  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="19" x2="12" y2="5"/><polyline points="5 12 12 5 19 12"/></svg>
                </button>
              </div>
            </div>
          </form>

          <div class="suggest-list" id="suggestList">
            <div class="sug-hdr"><span>&#x2726;</span><span>Suggested</span></div>
            <button type="button" class="sug-item" data-prompt="Find all positive integers n such that n^2 + 19 is a perfect square. Show a concise proof.">
              <span class="sug-t">Prove a Diophantine perfect square bound</span>
              <span class="sug-d">Find all positive integers n where n^2 + 19 is a square</span>
            </button>
            <button type="button" class="sug-item" data-prompt="Write a lock-free C++20 ring buffer for single-producer single-consumer telemetry with acquire/release atomics.">
              <span class="sug-t">Draft a lock-free C++20 SPSC ring buffer</span>
              <span class="sug-d">acquire/release memory ordering and cache-line padding</span>
            </button>
            <button type="button" class="sug-item" data-prompt="Explain why external middle-core RK2 recurrence benefits Sparse MoE models more than dense transformers in 4 bullet points.">
              <span class="sug-t">Explain External LoopMoE scaling intuition</span>
              <span class="sug-d">expert-path diversity vs. dense weight repetition</span>
            </button>
          </div>
        </div>
      </div>

      <!-- SEARCHABLE MODEL PICKER POPOVER -->
      <div id="modelPop" popover="auto">
        <div class="pop-search">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><line x1="20" y1="20" x2="16.65" y2="16.65"/></svg>
          <input id="modelSearch" type="search" placeholder="Filter Sparse MoE GGUFs..." aria-label="Filter models">
        </div>
        <div class="pop-list" id="modelList"></div>
        <div class="pop-foot">
          <span>Sparse MoE (n_expert &gt; 0)</span>
          <span id="modelCnt">0 models</span>
        </div>
      </div>
    </section>

    <!-- VIEW: NOTES SCRATCHPAD -->
    <section class="view" id="view-notes">
      <div class="page-scroll"><div class="page-col">
        <div class="pg-head">
          <div>
            <h2 class="pg-title">Studio Notes</h2>
            <p class="pg-sub">Persistent local Markdown scratchpad. Attach any note directly into your next Moebix prompt.</p>
          </div>
          <button type="button" class="btn pri" id="btnNewNote">+ New Note</button>
        </div>
        <div class="notes-grid">
          <div class="card"><div class="note-list" id="noteList"></div></div>
          <div class="card note-ed">
            <input id="noteTitle" class="note-title" type="text" placeholder="Note title...">
            <textarea id="noteBody" class="note-body" placeholder="Write prompts, math lemmas, code snippets, or benchmark notes..."></textarea>
            <div class="fld-r">
              <button type="button" class="btn danger" id="btnDelNote">Delete</button>
              <button type="button" class="btn pri" id="btnUseNote">Attach to Chat &rarr;</button>
            </div>
          </div>
        </div>
      </div></div>
    </section>

    <!-- VIEW: ENGINE & RK2 TELEMETRY -->
    <section class="view" id="view-tele">
      <div class="page-scroll"><div class="page-col">
        <div class="pg-head">
          <div>
            <h2 class="pg-title">Engine &amp; RK2 Telemetry</h2>
            <p class="pg-sub">Live Norm-Matched Midpoint RK2 loop schedule, scaling-law parameters, and hybrid GPU/RAM placement.</p>
          </div>
          <button type="button" class="btn" id="btnOpenCfgFromTele">Tune Parameters</button>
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
          <div class="lbar-leg"><span>Stone: Entry / Exit (R=1)</span><span style="color:var(--brass)">Brass: Looped Core [S..E] (RK2 R=2)</span></div>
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
  </main>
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
      <label class="fld-r" style="cursor:pointer;font-size:12.6px"><span>RK2 GPU RMS Norm-Match</span><input id="cNorm" type="checkbox" checked></label>
      <div class="fld">
        <label for="cTheme">Appearance</label>
        <select id="cTheme">
          <option value="system">System Default</option>
          <option value="dark">Dark &mdash; Smoked Walnut</option>
          <option value="light">Light &mdash; Archival Paper</option>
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
  const KEY_CHATS = "moebix_chats_v4";
  const KEY_NOTES = "moebix_notes_v4";
  const KEY_CFG   = "moebix_cfg_v4";
  const KEY_CS    = "color-scheme";

  const PRESETS = {
    general: { label: "", thinking: true, verifyMode: "off", temperature: 0.6, sys: "" },
    code:    { label: "Code Architect", thinking: true, verifyMode: "off", temperature: 0.35, sys: "You are a principal systems engineer. Write clean, bug-free, production-ready code with concise explanations." },
    math:    { label: "Math & Proof", thinking: true, verifyMode: "auto", temperature: 0.6, sys: "Solve step by step with rigorous mathematical justification. Present the final answer cleanly in \\boxed{...}." },
    concise: { label: "Concise Analyst", thinking: false, verifyMode: "off", temperature: 0.4, sys: "Respond directly with crisp, structured bullet points and zero filler." }
  };

  const DEF = {
    thinking: true, reasonVis: "collapsed", verifyMode: "off", preset: "general",
    maxTokens: 4096, temperature: 0.6, topP: 0.95, topK: 40,
    repeatPenalty: 1.0, seed: 42, rkBeta: 0.15, normMatch: true,
    verifyBranches: 3, decodeMargin: 0.0, systemPrompt: ""
  };

  let cfg = Object.assign({}, DEF);
  try { Object.assign(cfg, JSON.parse(localStorage.getItem(KEY_CFG) || "{}")); } catch (_) {}
  let chats = [];
  try { chats = JSON.parse(localStorage.getItem(KEY_CHATS) || "[]"); } catch (_) {}
  if (!Array.isArray(chats) || !chats.length) chats = [mkChat()];
  let notes = [];
  try { notes = JSON.parse(localStorage.getItem(KEY_NOTES) || "[]"); } catch (_) {}
  if (!Array.isArray(notes) || !notes.length) {
    notes = [{ id: "n_welcome", title: "RK2 Experiment Notes", body: "# Moebix LoopMoE Notes\n\n- Middle-core RK2 [S..E], beta=0.15\n- Zero retraining, single-pass VRAM\n", ts: Date.now() }];
  }

  let curChatId = chats[0].id;
  let curNoteId = notes[0].id;
  let models = [];
  let activeModelId = "";
  let serverCtx = 8192;
  let attachments = [];
  let abortCtrl = null;
  let busy = false;
  let stickyScroll = true;

  function mkChat() {
    return { id: "c_" + Date.now() + "_" + Math.random().toString(36).slice(2, 6), title: "New Chat", pinned: false, messages: [] };
  }
  const curChat = () => chats.find(c => c.id === curChatId) || chats[0];
  const curNote = () => notes.find(n => n.id === curNoteId) || notes[0];
  function saveChats() { try { localStorage.setItem(KEY_CHATS, JSON.stringify(chats.slice(0, 60))); } catch (_) {} }
  function saveNotes() { try { localStorage.setItem(KEY_NOTES, JSON.stringify(notes.slice(0, 60))); } catch (_) {} }
  function saveCfg()   { try { localStorage.setItem(KEY_CFG, JSON.stringify(cfg)); } catch (_) {} }

  // Modern Web Guidance dark-mode-toggle: meta color-scheme + system revert
  const themeMeta = document.querySelector('meta[name="color-scheme"]');
  function getStoredTheme() {
    try { const v = localStorage.getItem(KEY_CS); return (v === "light" || v === "dark") ? v : null; } catch (_) { return null; }
  }
  function getSysTheme() { return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"; }
  function applyTheme(val) {
    if (val === "light" || val === "dark") {
      themeMeta.content = val;
      try { localStorage.setItem(KEY_CS, val); } catch (_) {}
    } else {
      themeMeta.content = "light dark";
      try { localStorage.removeItem(KEY_CS); } catch (_) {}
    }
    $("cTheme").value = getStoredTheme() || "system";
  }
  $("btnTheme").addEventListener("click", () => {
    const rendered = getStoredTheme() || getSysTheme();
    const target = rendered === "dark" ? "light" : "dark";
    applyTheme(target === getSysTheme() ? "system" : target);
  });
  window.addEventListener("storage", e => {
    if (e.key === KEY_CS) applyTheme(getStoredTheme() || "system");
  });

  function esc(s) {
    return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;");
  }
  function highlightCode(raw) {
    const re = /(\/\/[^\n]*|\/\*[\s\S]*?\*\/|#[^\n]*)|("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|\b(const|let|var|function|return|if|else|for|while|switch|case|break|continue|struct|class|enum|namespace|template|typename|auto|constexpr|static|inline|virtual|override|public|private|protected|void|true|false|nullptr|null|def|import|from|as|with|try|except|async|await|fn|pub|mut|match|impl|use)\b|\b(int|float|double|bool|char|size_t|uint32_t|int32_t|int64_t|uint64_t|std|string|vector|atomic)\b|\b(\d+(?:\.\d+)?[uUlLfF]?)\b/g;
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
        out += `<div class="code-blk"><div class="code-hdr"><span>${esc(lang || "code")}</span><button type="button" class="copy-code">Copy</button></div><pre><code>${highlightCode(code)}</code></pre></div>`;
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
  const ICO_NOTE  = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>';
  const ICO_MARK  = '<svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3z"/></svg>';

  function setStatus(kind, txt) {
    $("sDot").className = "sdot " + kind;
    $("sTxt").textContent = txt;
  }

  function updateModelUI() {
    const m = models.find(x => x.id === activeModelId) || models[0];
    if (!m) return;
    activeModelId = m.id;
    const el = m.ext_loop || {};
    const nL = el.n_layer || 24, nE = el.n_expert || 32;
    const s = Math.floor(0.33 * nL), e = Math.floor(0.67 * nL) - 1;
    $("modelBtnLbl").textContent = m.id;
    $("heroModel").textContent   = m.id;
    $("heroSpec").innerHTML =
      `<span class="chip accent">RK2 [${s}..${e}] &middot; &beta;=${Number(cfg.rkBeta).toFixed(2)}</span>` +
      `<span class="chip">${esc(el.arch || "moe")} &middot; ${nL}L &middot; ${nE}E</span>` +
      `<span class="chip">Single-Pass VRAM</span>`;
    renderModelPop($("modelSearch").value);
    renderLayerStrip(null);
  }

  function renderModelPop(filter) {
    const q = (filter || "").trim().toLowerCase();
    const list = $("modelList"); list.innerHTML = "";
    const filtered = models.filter(m => !q || m.id.toLowerCase().includes(q) || (m.ext_loop?.arch || "").toLowerCase().includes(q));
    $("modelCnt").textContent = `${models.length} model${models.length === 1 ? "" : "s"}`;
    if (!filtered.length) {
      list.innerHTML = '<div style="padding:14px;text-align:center;color:var(--fg-3);font-size:12px">No matching Sparse MoE models</div>';
      return;
    }
    for (const m of filtered) {
      const el = m.ext_loop || {};
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "pop-item" + (m.id === activeModelId ? " active" : "");
      const topStr = el.n_expert_used ? ` top-${el.n_expert_used}` : "";
      const lStr = el.n_layer ? ` \u00b7 ${el.n_layer}L` : "";
      const eStr = el.n_expert ? ` \u00b7 ${el.n_expert}E${topStr}` : "";
      btn.innerHTML = `<div><div class="pop-name">${esc(m.id)}</div><div class="pop-meta">${esc(el.arch || "moe")}${lStr}${eStr}</div></div>` +
                      (m.id === activeModelId ? '<span style="color:var(--brass);font-size:13px">&#10003;</span>' : "");
      btn.addEventListener("click", () => {
        activeModelId = m.id;
        updateModelUI();
        try { $("modelPop").hidePopover(); } catch (_) {}
      });
      list.appendChild(btn);
    }
  }

  function renderLayerStrip(t) {
    const strip = $("layerStrip"); strip.innerHTML = "";
    const m = models.find(x => x.id === activeModelId) || models[0];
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
    $("hdrTele").innerHTML = `<b>${tps}</b> t/s &middot; RK2 <b>[${ls}..${le}]</b> &middot; &rho; <b>${rho}&times;</b>`;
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
    if (t.mean_margin > 0) parts.push(`margin <b>${Number(t.mean_margin).toFixed(2)}</b>`);
    if (t.verify_triggered) parts.push(`verified <b>${Number(t.verify_branches||1)}x</b> (${Math.round(Number(t.verify_consensus||1)*100)}%)`);
    return parts.map(p => `<span>${p}</span>`).join("");
  }

  // Incremental per-message DOM patching (preserves <details> state & selection during SSE)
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
    const head = document.createElement("div");
    head.className = "a-head";
    head.innerHTML = `<span class="a-dot">${ICO_MARK}</span><span>${esc(msg.model || activeModelId || "Moebix")}</span>`;

    const details = document.createElement("details");
    details.className = "reason"; details.hidden = true;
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
    acts.innerHTML =
      `<button type="button" class="act" data-act="copy" title="Copy answer">${ICO_COPY}</button>` +
      `<button type="button" class="act" data-act="savenote" title="Save reply to Notes">${ICO_NOTE}</button>` +
      `<button type="button" class="act" data-act="regen" title="Regenerate"${isLast ? "" : " hidden"}>${ICO_REGEN}</button>`;
    const tele = document.createElement("div"); tele.className = "tele-strip";
    bar.append(acts, tele);
    art.append(head, details, md, bar);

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
      if (!refs.userToggled) refs.details.open = (cfg.reasonVis === "expanded");
    }
    const ans = parsed.answer || (msg.streaming ? "" : (!parsed.thought ? (msg.content || "") : ""));
    refs.md.innerHTML = ans ? renderMd(ans) : (msg.streaming && !parsed.thought ? '<span style="color:var(--fg-3)">Thinking...</span>' : "");
    refs.tele.innerHTML = msg.tele ? formatTele(msg.tele, msg.ttftMs) : (msg.streaming ? "<span>streaming...</span>" : "");
    if (refs.regenBtn) refs.regenBtn.hidden = !isLast || busy;
  }

  let activeRefs = null;
  function rebuildChat() {
    const ch = curChat();
    $("topTitle").textContent = ch.title || "New Chat";
    const empty = ch.messages.length === 0;
    $("view-chat").classList.toggle("empty", empty);
    if (empty) $("jumpBtn").hidden = true;
    const col = $("chatCol"); col.innerHTML = ""; activeRefs = null;
    ch.messages.forEach((m, i) => {
      const refs = createMessageNode(m, i, i === ch.messages.length - 1);
      col.appendChild(refs.art);
      if (m.role === "assistant" && i === ch.messages.length - 1) activeRefs = refs;
    });
    const lastA = [...ch.messages].reverse().find(x => x.role === "assistant" && x.tele);
    if (lastA) updateTelemetry(lastA.tele, lastA.ttftMs);
    renderSidebarChats();
    if (!empty) scrollToBottom(true);
  }
)HTML";

    static const char * const kJs3 = R"HTML(
  function scrollToBottom(force) {
    const sc = $("chatScroll");
    if (force || stickyScroll) {
      sc.scrollTop = sc.scrollHeight;
      $("jumpBtn").hidden = true;
    }
  }
  $("chatScroll").addEventListener("scroll", () => {
    const sc = $("chatScroll");
    stickyScroll = (sc.scrollHeight - sc.scrollTop - sc.clientHeight) < 80;
    $("jumpBtn").hidden = stickyScroll;
  });
  $("jumpBtn").addEventListener("click", () => { stickyScroll = true; scrollToBottom(true); });

  function renderSidebarChats() {
    const q = ($("sideSearch").value || "").trim().toLowerCase();
    const pList = $("pinnedList"), rList = $("recentList");
    pList.innerHTML = ""; rList.innerHTML = "";
    const filtered = chats.filter(c => !q || (c.title || "").toLowerCase().includes(q) || c.messages.some(m => (m.content || "").toLowerCase().includes(q)));
    const pinned = filtered.filter(c => c.pinned);
    const recent = filtered.filter(c => !c.pinned);
    $("pinnedSec").hidden = pinned.length === 0;

    const addRow = (c, container) => {
      const el = document.createElement("div");
      el.className = "chat-item" + (c.id === curChatId ? " active" : "");
      el.innerHTML =
        `<span class="ctitle">${esc(c.title || "New Chat")}</span>` +
        `<span class="cacts">` +
          `<button type="button" class="cact${c.pinned ? " pinned" : ""}" data-ca="pin" title="${c.pinned ? "Unpin" : "Pin"}">&#9733;</button>` +
          `<button type="button" class="cact del" data-ca="del" title="Delete">&times;</button>` +
        `</span>`;
      el.addEventListener("click", e => {
        const b = e.target.closest("button");
        if (b) {
          e.stopPropagation();
          if (b.dataset.ca === "pin") { c.pinned = !c.pinned; saveChats(); renderSidebarChats(); }
          else if (b.dataset.ca === "del") {
            chats = chats.filter(x => x.id !== c.id);
            if (!chats.length) chats = [mkChat()];
            if (curChatId === c.id) curChatId = chats[0].id;
            saveChats(); rebuildChat();
          }
          return;
        }
        curChatId = c.id;
        switchView("chat");
        rebuildChat();
      });
      container.appendChild(el);
    };
    pinned.forEach(c => addRow(c, pList));
    recent.forEach(c => addRow(c, rList));
  }

  function renderAttachments() {
    const strip = $("attStrip");
    strip.innerHTML = "";
    strip.hidden = attachments.length === 0;
    attachments.forEach((a, i) => {
      const chip = document.createElement("span");
      chip.className = "att-chip";
      chip.innerHTML = `<span>${esc(a.name)} (${Math.max(1, Math.round(a.content.length / 1024))} KB)</span><button type="button" aria-label="Remove">&times;</button>`;
      chip.querySelector("button").addEventListener("click", () => {
        attachments.splice(i, 1); renderAttachments(); updateTokEst();
      });
      strip.appendChild(chip);
    });
  }

  function renderNotes() {
    $("notesCnt").textContent = String(notes.length);
    const list = $("noteList"); list.innerHTML = "";
    const q = ($("sideSearch").value || "").trim().toLowerCase();
    const visible = notes.filter(n => !q || (n.title || "").toLowerCase().includes(q) || (n.body || "").toLowerCase().includes(q));
    for (const n of visible) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "note-item" + (n.id === curNoteId ? " active" : "");
      btn.innerHTML = `<b>${esc(n.title || "Untitled Note")}</b><span>${n.body.length} chars</span>`;
      btn.addEventListener("click", () => { curNoteId = n.id; renderNotes(); });
      list.appendChild(btn);
    }
    const cn = curNote();
    if (cn) {
      $("noteTitle").value = cn.title || "";
      $("noteBody").value  = cn.body || "";
    }
  }
  $("noteTitle").addEventListener("input", () => { const n = curNote(); if (n) { n.title = $("noteTitle").value; saveNotes(); renderNotes(); } });
  $("noteBody").addEventListener("input", () => { const n = curNote(); if (n) { n.body = $("noteBody").value; saveNotes(); } });
  $("btnNewNote").addEventListener("click", () => {
    const n = { id: "n_" + Date.now(), title: "Untitled Note", body: "", ts: Date.now() };
    notes.unshift(n); curNoteId = n.id; saveNotes(); renderNotes(); $("noteTitle").focus();
  });
  $("btnDelNote").addEventListener("click", () => {
    notes = notes.filter(x => x.id !== curNoteId);
    if (!notes.length) notes = [{ id: "n_" + Date.now(), title: "Untitled Note", body: "", ts: Date.now() }];
    curNoteId = notes[0].id; saveNotes(); renderNotes();
  });
  $("btnUseNote").addEventListener("click", () => {
    const n = curNote(); if (!n || !n.body.trim()) return;
    attachments.push({ name: (n.title || "note") + ".md", content: n.body });
    renderAttachments(); switchView("chat"); updateTokEst(); $("promptIn").focus();
  });

  function switchView(v) {
    document.querySelectorAll(".view").forEach(el => el.classList.toggle("active", el.id === "view-" + v));
    document.querySelectorAll(".nav-row[data-view]").forEach(el => el.classList.toggle("active", el.dataset.view === v));
    if (v === "notes") renderNotes();
  }
  document.querySelectorAll(".nav-row[data-view]").forEach(b => b.addEventListener("click", () => switchView(b.dataset.view)));

  function applyPreset(key) {
    const p = PRESETS[key]; if (!p) return;
    cfg.preset = key;
    cfg.thinking = p.thinking;
    cfg.verifyMode = p.verifyMode;
    cfg.temperature = p.temperature;
    cfg.systemPrompt = p.sys;
    saveCfg(); syncControls();
    switchView("chat");
    $("promptIn").focus();
  }
  document.querySelectorAll(".preset-btn").forEach(b => b.addEventListener("click", () => applyPreset(b.dataset.preset)));

  function syncControls() {
    $("btnThink").classList.toggle("on", !!cfg.thinking);
    $("lblThink").textContent = cfg.thinking ? "Thinking" : "No Think";
    const rvMap = { collapsed: "Thought: Collapsed", expanded: "Thought: Open", hidden: "Thought: Hidden" };
    $("lblReasonVis").textContent = rvMap[cfg.reasonVis] || "Thought: Collapsed";
    const vmMap = { off: "1-Try RK2", auto: "Auto Verify", sc: "SC Verify", refine: "Refine" };
    $("lblVerify").textContent = vmMap[cfg.verifyMode] || "1-Try RK2";
    $("btnVerify").classList.toggle("on", cfg.verifyMode !== "off");

    const pr = PRESETS[cfg.preset];
    $("topPreset").hidden = !pr || !pr.label;
    if (pr && pr.label) $("topPreset").textContent = pr.label;
    document.querySelectorAll(".preset-btn").forEach(b => b.classList.toggle("active", b.dataset.preset === cfg.preset));

    $("cSys").value = cfg.systemPrompt || "";
    $("cMaxTok").value = cfg.maxTokens;
    $("cSeed").value = cfg.seed;
    $("cTemp").value = cfg.temperature; $("vTemp").textContent = Number(cfg.temperature).toFixed(2);
    $("cTopP").value = cfg.topP;        $("vTopP").textContent = Number(cfg.topP).toFixed(2);
    $("cTopK").value = cfg.topK;
    $("cRep").value  = cfg.repeatPenalty;
    $("cBeta").value = cfg.rkBeta;      $("vBeta").textContent = Number(cfg.rkBeta).toFixed(2);
    $("cBr").value   = cfg.verifyBranches;
    $("cDm").value   = cfg.decodeMargin;
    $("cNorm").checked = !!cfg.normMatch;
    $("cTheme").value = getStoredTheme() || "system";
    updateModelUI();
  }

  function updateTokEst() {
    const ch = curChat();
    const chars = ch.messages.reduce((a, m) => a + (m.content || "").length, 0)
                + attachments.reduce((a, x) => a + x.content.length, 0)
                + $("promptIn").value.length;
    $("tokEst").textContent = `${Math.ceil(chars / 4)} / ${serverCtx}`;
  }

  function setBusy(v) {
)HTML";

    static const char * const kJs4 = R"HTML(
    busy = v;
    $("sendBtn").hidden = v;
    $("stopBtn").hidden = !v;
    setStatus(v ? "busy" : "ok", v ? "generating..." : "ready");
    if (activeRefs && activeRefs.regenBtn) activeRefs.regenBtn.hidden = v;
  }

  async function sendPrompt(overrideText) {
    if (busy) return;
    const rawIn = (overrideText !== undefined ? overrideText : $("promptIn").value).trim();
    if (!rawIn && !attachments.length) return;

    let prompt = rawIn;
    if (attachments.length) {
      const prefix = attachments.map(a => `[File: ${a.name}]\n\`\`\`\n${a.content}\n\`\`\``).join("\n\n");
      prompt = prefix + (rawIn ? "\n\n" + rawIn : "");
      attachments = []; renderAttachments();
    }

    const ch = curChat();
    if (overrideText === undefined) {
      ch.messages.push({ role: "user", content: prompt });
      if (ch.messages.length === 1) ch.title = (rawIn || "Attached File").slice(0, 42);
      $("promptIn").value = "";
    }
    const asst = { role: "assistant", content: "", model: activeModelId, streaming: true, tele: null, ttftMs: 0, reasonSec: 0 };
    ch.messages.push(asst);
    saveChats();
    switchView("chat");
    stickyScroll = true;
    rebuildChat();
    updateTokEst();

    const apiMsgs = [];
    if (cfg.systemPrompt && cfg.systemPrompt.trim()) apiMsgs.push({ role: "system", content: cfg.systemPrompt.trim() });
    for (let i = 0; i < ch.messages.length - 1; i++) {
      const m = ch.messages[i];
      const txt = m.role === "assistant" ? (splitReasoning(m.content).answer || m.content) : m.content;
      apiMsgs.push({ role: m.role, content: txt });
    }

    abortCtrl = new AbortController();
    setBusy(true);
    const t0 = performance.now();
    let firstTok = 0, reasonEnd = 0, rafPending = false;
    const schedulePatch = () => {
      if (rafPending) return;
      rafPending = true;
      requestAnimationFrame(() => {
        rafPending = false;
        if (activeRefs) patchAssistantNode(activeRefs, asst, true);
        scrollToBottom(false);
      });
    };

    try {
      const resp = await fetch("/v1/chat/completions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: abortCtrl.signal,
        body: JSON.stringify({
          model: activeModelId,
          messages: apiMsgs,
          stream: true,
          enable_thinking: cfg.thinking,
          verify_mode: cfg.verifyMode,
          verify_branches: cfg.verifyBranches,
          max_tokens: cfg.maxTokens,
          temperature: cfg.temperature,
          top_p: cfg.topP,
          top_k: cfg.topK,
          repeat_penalty: cfg.repeatPenalty,
          seed: cfg.seed,
          loop_rk_beta: cfg.rkBeta,
          loop_rk_norm_match: cfg.normMatch,
          decode_rk2_margin: cfg.decodeMargin
        })
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
      const reader = resp.body.getReader(), dec = new TextDecoder();
      let buf = "";
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf("\n")) !== -1) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if (payload === "[DONE]") continue;
          let obj; try { obj = JSON.parse(payload); } catch (_) { continue; }
          if (obj.verified_content) asst.content = obj.verified_content;
          const delta = obj.choices?.[0]?.delta?.content;
          if (delta) {
            if (!firstTok) { firstTok = performance.now(); asst.ttftMs = firstTok - t0; }
            asst.content += delta;
            const sp = splitReasoning(asst.content);
            if (sp.thought && sp.inThought) asst.reasonSec = (performance.now() - (firstTok || t0)) / 1000;
            else if (sp.thought && !reasonEnd) { reasonEnd = performance.now(); asst.reasonSec = (reasonEnd - (firstTok || t0)) / 1000; }
            schedulePatch();
          }
          if (obj.ext_loop) { asst.tele = obj.ext_loop; updateTelemetry(obj.ext_loop, asst.ttftMs); }
        }
      }
    } catch (err) {
      if (err.name !== "AbortError") asst.content += `\n\n> **Error:** ${err.message}`;
    } finally {
      asst.streaming = false;
      abortCtrl = null;
      setBusy(false);
      saveChats();
      if (activeRefs) patchAssistantNode(activeRefs, asst, true);
      scrollToBottom(false);
      updateTokEst();
    }
  }

  // Event bindings
  function toggleSidebar(force) {
    const closed = force !== undefined ? !force : !$("appShell").classList.contains("side-closed");
    $("appShell").classList.toggle("side-closed", closed);
    $("btnShowSide").hidden = !closed;
  }
  $("btnHideSide").addEventListener("click", () => toggleSidebar(false));
  $("btnShowSide").addEventListener("click", () => toggleSidebar(true));

  $("btnNewChat").addEventListener("click", () => {
    const c = mkChat(); chats.unshift(c); curChatId = c.id; saveChats(); switchView("chat"); rebuildChat(); $("promptIn").focus();
  });
  $("sideSearch").addEventListener("input", () => { renderSidebarChats(); renderNotes(); });
  $("modelSearch").addEventListener("input", e => renderModelPop(e.target.value));

  $("btnAttach").addEventListener("click", () => $("fileIn").click());
  $("fileIn").addEventListener("change", async () => {
    for (const f of $("fileIn").files || []) {
      if (f.size > 512 * 1024) continue;
      const txt = await f.text();
      if (!txt.includes("\u0000")) attachments.push({ name: f.name, content: txt });
    }
    $("fileIn").value = "";
    renderAttachments(); updateTokEst();
  });

  $("btnThink").addEventListener("click", () => { cfg.thinking = !cfg.thinking; saveCfg(); syncControls(); });
  $("btnReasonVis").addEventListener("click", () => {
    const ord = ["collapsed", "expanded", "hidden"];
    cfg.reasonVis = ord[(ord.indexOf(cfg.reasonVis) + 1) % ord.length];
    saveCfg(); syncControls(); rebuildChat();
  });
  $("btnVerify").addEventListener("click", () => {
    const ord = ["off", "auto", "sc", "refine"];
    cfg.verifyMode = ord[(ord.indexOf(cfg.verifyMode) + 1) % ord.length];
    saveCfg(); syncControls();
  });

  $("chatForm").addEventListener("submit", e => { e.preventDefault(); sendPrompt(); });
  $("promptIn").addEventListener("input", updateTokEst);
  $("promptIn").addEventListener("keydown", e => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) { e.preventDefault(); sendPrompt(); }
  });
  $("stopBtn").addEventListener("click", () => { if (abortCtrl) abortCtrl.abort(); });

  $("suggestList").addEventListener("click", e => {
    const b = e.target.closest(".sug-item");
    if (b && b.dataset.prompt) { $("promptIn").value = b.dataset.prompt; sendPrompt(); }
  });

  $("chatCol").addEventListener("click", e => {
    const cp = e.target.closest(".copy-code");
    if (cp) {
      const code = cp.closest(".code-blk")?.querySelector("code")?.textContent || "";
      navigator.clipboard?.writeText(code).catch(() => {});
      cp.textContent = "Copied"; setTimeout(() => { cp.textContent = "Copy"; }, 1100);
      return;
    }
    const act = e.target.closest(".act");
    if (!act) return;
    const art = act.closest(".msg");
    const idx = Number(art?.dataset.idx);
    const ch = curChat(), m = ch.messages[idx];
    if (!m) return;
    if (act.dataset.act === "copy") {
      const t = m.role === "assistant" ? (splitReasoning(m.content).answer || m.content) : m.content;
      navigator.clipboard?.writeText(t).catch(() => {});
    } else if (act.dataset.act === "savenote") {
      const ans = splitReasoning(m.content).answer || m.content;
      const n = { id: "n_" + Date.now(), title: (ch.title || "Saved Reply").slice(0, 44), body: ans, ts: Date.now() };
      notes.unshift(n); curNoteId = n.id; saveNotes(); renderNotes();
    } else if (act.dataset.act === "regen" && !busy) {
      ch.messages.pop();
      const prevU = ch.messages[ch.messages.length - 1];
      if (prevU && prevU.role === "user") sendPrompt(prevU.content);
    } else if (act.dataset.act === "edit" && !busy) {
      $("promptIn").value = m.content;
      ch.messages = ch.messages.slice(0, idx);
      saveChats(); rebuildChat(); $("promptIn").focus();
    }
  });

  $("btnExport").addEventListener("click", () => {
    const ch = curChat();
    const md = `# ${ch.title || "Moebix Session"}\n\n` + ch.messages.map(m => `## ${m.role === "user" ? "User" : "Moebix"}\n\n${m.role === "assistant" ? (splitReasoning(m.content).answer || m.content) : m.content}`).join("\n\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([md], { type: "text/markdown" }));
    a.download = (ch.title || "moebix-chat").replace(/[^a-z0-9_-]+/gi, "-").toLowerCase() + ".md";
    a.click(); URL.revokeObjectURL(a.href);
  });

  const dlg = $("cfgDlg");
  const openCfg = () => { syncControls(); dlg.showModal(); };
  $("btnSettings").addEventListener("click", openCfg);
  $("btnQuickCfg").addEventListener("click", openCfg);
  $("btnOpenCfgFromTele").addEventListener("click", openCfg);
  $("closeCfgBtn").addEventListener("click", () => dlg.close());
  $("doneCfgBtn").addEventListener("click", () => dlg.close());
  dlg.addEventListener("click", e => {
    const r = dlg.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) dlg.close();
  });
  $("resetCfgBtn").addEventListener("click", () => { cfg = Object.assign({}, DEF); saveCfg(); syncControls(); });
  $("cSys").addEventListener("input", e => { cfg.systemPrompt = e.target.value; saveCfg(); });
  $("cMaxTok").addEventListener("change", e => { cfg.maxTokens = Math.max(32, Math.min(32768, Number(e.target.value)||4096)); saveCfg(); });
  $("cSeed").addEventListener("change", e => { cfg.seed = Math.max(0, Number(e.target.value)||42); saveCfg(); });
  $("cTemp").addEventListener("input", e => { cfg.temperature = Number(e.target.value); $("vTemp").textContent = cfg.temperature.toFixed(2); saveCfg(); });
  $("cTopP").addEventListener("input", e => { cfg.topP = Number(e.target.value); $("vTopP").textContent = cfg.topP.toFixed(2); saveCfg(); });
  $("cTopK").addEventListener("change", e => { cfg.topK = Math.max(0, Number(e.target.value)||40); saveCfg(); });
  $("cRep").addEventListener("change", e => { cfg.repeatPenalty = Math.max(1.0, Number(e.target.value)||1.0); saveCfg(); });
  $("cBeta").addEventListener("input", e => { cfg.rkBeta = Number(e.target.value); $("vBeta").textContent = cfg.rkBeta.toFixed(2); saveCfg(); updateModelUI(); });
  $("cBr").addEventListener("change", e => { cfg.verifyBranches = Math.max(1, Math.min(9, Number(e.target.value)||3)); saveCfg(); });
  $("cDm").addEventListener("change", e => { cfg.decodeMargin = Math.max(0, Number(e.target.value)||0); saveCfg(); });
  $("cNorm").addEventListener("change", e => { cfg.normMatch = e.target.checked; saveCfg(); });
  $("cTheme").addEventListener("change", e => applyTheme(e.target.value));

  document.addEventListener("keydown", e => {
    if ((e.ctrlKey || e.metaKey) && e.key === ",") { e.preventDefault(); openCfg(); }
    else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "b") { e.preventDefault(); toggleSidebar(); }
    else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); toggleSidebar(true); $("sideSearch").focus(); }
    else if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === "o") { e.preventDefault(); $("btnNewChat").click(); }
    else if (e.key === "/" && !["INPUT","TEXTAREA","SELECT"].includes(document.activeElement?.tagName)) { e.preventDefault(); switchView("chat"); $("promptIn").focus(); }
    else if (e.key === "Escape" && busy && abortCtrl) { abortCtrl.abort(); }
  });

  async function init() {
    syncControls();
    renderNotes();
    try {
      const [h, m] = await Promise.all([fetch("/health").then(r => r.json()), fetch("/v1/models").then(r => r.json())]);
      setStatus("ok", "ready");
      if (h.default_ctx_size > 0) serverCtx = h.default_ctx_size;
      models = m.data || [];
      if (h.default_model) {
        const found = models.find(x => x.id === h.default_model || h.default_model.includes(x.id));
        if (found) activeModelId = found.id;
      }
      if (!activeModelId && models[0]) activeModelId = models[0].id;
      if (!localStorage.getItem(KEY_CFG)) {
        if (typeof h.default_thinking === "boolean") cfg.thinking = h.default_thinking;
        if (h.default_verify_mode) cfg.verifyMode = h.default_verify_mode;
      }
      syncControls();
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
        std::string(kCss1) + kCss2 + kCss3 + kBody + kBody2 + kJs1 + kJs2 + kJs3 + kJs4;
    return kFull;
}

} // namespace ext_loop
