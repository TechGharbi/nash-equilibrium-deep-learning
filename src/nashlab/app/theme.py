"""Thème NASH AI LAB : CSS (assets/style.css), logo, hero, cartes, diagrammes. Aucune logique scientifique ici."""
import html
from pathlib import Path

import streamlit as st

CSS_PATH = Path(__file__).parent / "assets" / "style.css"
ICONS = {  # icônes Lucide (SVG inline, licence ISC)
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M15 2v2M15 20v2M2 15h2M2 9h2M20 15h2M20 9h2M9 2v2M9 20v2"/>',
    "shield": '<path d="M20 13c0 5-3.5 7.5-7.7 8.9a1 1 0 0 1-.6 0C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.2-2.7a1.2 1.2 0 0 1 1.6 0C14.5 3.8 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/>',
    "timer": '<path d="M10 2h4"/><path d="M12 14l3-3"/><circle cx="12" cy="14" r="8"/>',
    "ruler": '<path d="M21.3 15.3 8.7 2.7a1 1 0 0 0-1.4 0L2.7 7.3a1 1 0 0 0 0 1.4l12.6 12.6a1 1 0 0 0 1.4 0l4.6-4.6a1 1 0 0 0 0-1.4z"/><path d="m7.5 10.5 2 2M10.5 7.5l2 2M13.5 4.5l2 2M4.5 13.5l2 2"/>',
}


def icon(name, color="#22D3EE", size=22):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" '
            f'stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')


def inject_css():
    st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


LOGO = ('<svg width="40" height="40" viewBox="0 0 40 40" fill="none"><defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0" stop-color="#22D3EE"/><stop offset="1" stop-color="#A855F7"/></linearGradient></defs>'
        '<rect x="3" y="3" width="15" height="15" rx="3" stroke="url(#lg)" stroke-width="2"/><rect x="22" y="22" width="15" height="15" rx="3" stroke="url(#lg)" stroke-width="2"/>'
        '<circle cx="29.5" cy="10.5" r="4" fill="#22D3EE"/><circle cx="10.5" cy="29.5" r="4" fill="#A855F7"/>'
        '<path d="M18 12 25.5 10.5M12.5 18 10.5 25.5M17 29.5H22M29.5 14.5V22" stroke="url(#lg)" stroke-width="1.6"/></svg>')


def _network_svg():
    pts = [(300, 262), (390, 160), (450, 232), (530, 130), (560, 215), (640, 170), (660, 262), (730, 118), (745, 215)]
    edges = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 4), (3, 5), (4, 5), (4, 6), (5, 6), (5, 7), (6, 8), (7, 8), (2, 6), (1, 4)]
    lines = "".join(f'<line x1="{pts[a][0]}" y1="{pts[a][1]}" x2="{pts[b][0]}" y2="{pts[b][1]}" stroke="{"#A855F7" if a < 3 else "#22D3EE"}" stroke-opacity=".6" stroke-width="1.4"/>' for a, b in edges)
    nodes = "".join(f'<circle class="pulse" cx="{x}" cy="{y}" r="7" fill="{"#D946EF" if i < 3 else "#22D3EE"}" style="animation-delay:{i * .3}s"/><circle cx="{x}" cy="{y}" r="13" fill="none" stroke="{"#A855F7" if i < 3 else "#22D3EE"}" stroke-opacity=".35"/>' for i, (x, y) in enumerate(pts))
    glass = 'fill="rgba(34,211,238,.07)" stroke="rgba(34,211,238,.45)"'
    txt = 'fill="#BFEFFF" font-family="Georgia,serif" font-style="italic"'
    cells = "".join(f'<rect x="{418 + j * 44}" y="{36 + i * 28}" width="42" height="26" {glass}/><text x="{439 + j * 44}" y="{54 + i * 28}" text-anchor="middle" font-size="12" {txt}>{v}</text>'
                    for i, row in enumerate([("2,1", "0,0"), ("0,0", "1,2")]) for j, v in enumerate(row))
    panels = (f'<rect x="405" y="22" width="102" height="72" rx="4" {glass}/>{cells}'
              f'<rect x="525" y="30" width="190" height="52" rx="4" {glass}/><text x="620" y="62" text-anchor="middle" font-size="15" {txt}>u₁(x,y) = xᵀ A y</text>'
              f'<rect x="560" y="98" width="150" height="62" rx="4" {glass}/><path d="M572 148 C600 148 610 108 635 108 C660 108 670 148 698 148" fill="none" stroke="#A855F7" stroke-width="2"/>'
              f'<text x="635" y="94" text-anchor="middle" font-size="11" {txt}>ε(x,y) = 0</text>')
    return f'<svg class="net" viewBox="0 0 760 300" preserveAspectRatio="xMaxYMid meet">{lines}{nodes}{panels}</svg>'


def hero():
    st.markdown(f'<div class="hero">{_network_svg()}<div class="copy"><div class="brand">{LOGO}<div>NASH AI LAB<small>Mixed Strategy Equilibrium — Optimization &amp; Deep Learning</small></div></div>'
                '<h1>Explore the Mathematics of Strategic Decisions</h1>'
                '<p>Discover Nash Equilibria through Exact Optimization and Neural Intelligence.</p></div></div>', unsafe_allow_html=True)


def section(title):
    st.markdown(f'<div class="sec">{html.escape(title)}</div>', unsafe_allow_html=True)


def stat_card(ic, label, value, sub="", tone="cyan"):
    return (f'<div class="glass stat tone-{tone}"><div class="top"><div class="ic">{icon(ic, size=20)}</div><div class="lab">{html.escape(label)}</div></div>'
            f'<div class="val">{html.escape(str(value))}</div><div class="sub">{html.escape(sub)}</div></div>')


def flow(nodes):
    """nodes : liste de (titre, détail)."""
    parts = []
    for i, (t, d) in enumerate(nodes):
        parts.append(f'<div class="node"><b>{html.escape(t)}</b><span>{html.escape(d)}</span></div>')
        if i < len(nodes) - 1:
            parts.append('<div class="arr">→</div>')
    st.markdown(f'<div class="flow">{"".join(parts)}</div>', unsafe_allow_html=True)


def note(text):
    st.markdown(f'<div class="note">{html.escape(text)}</div>', unsafe_allow_html=True)