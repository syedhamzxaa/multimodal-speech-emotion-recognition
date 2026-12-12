"""Colours, CSS and the HTML cards used by the dashboard."""
from html import escape

EMOTION_COLOURS = {
    "anger": "#eb6263", "disgust": "#2fbf45", "fear": "#9887ef", "joy": "#f2b417",
    "neutral": "#8f99b3", "sadness": "#338ced", "surprise": "#f4772e",
}
# one fixed colour per model, the same in every chart
MODEL_COLOURS = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]

CSS = """
<style>
.stApp { background:
    radial-gradient(1000px 600px at 90% -10%, rgba(124,92,255,.22), transparent 60%),
    radial-gradient(900px 600px at -10% 110%, rgba(0,184,200,.14), transparent 60%),
    #0d1020; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #1a1f3d 0%, #10132a 100%);
    border-right: 1px solid #2b3158; }
[data-testid="stHeader"] { background: transparent; }
h1, h2, h3 { letter-spacing: -.01em; }

.hero { border-radius: 22px; padding: 30px 34px; margin-bottom: 22px; color: white;
    background: linear-gradient(120deg, #6a4ce2 0%, #338ced 55%, #00a888 100%);
    box-shadow: 0 18px 40px rgba(72,76,220,.35), inset 0 1px 0 rgba(255,255,255,.35); }
.hero h1 { margin: 0 0 6px 0; padding: 0; font-size: 2.1rem; color: white; }
.hero p { margin: 0; opacity: .92; font-size: 1.05rem; }

.grid { display: grid; gap: 16px; margin-bottom: 18px;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); }
/* result cards need room for their bars */
.grid.results { grid-template-columns: repeat(auto-fit, minmax(235px, 1fr)); }
.card { border-radius: 18px; padding: 18px 20px; border: 1px solid #313866;
    background: linear-gradient(160deg, #1e2447 0%, #151933 100%);
    box-shadow: 0 14px 28px rgba(0,0,0,.38), inset 0 1px 0 rgba(255,255,255,.07);
    transition: transform .18s ease, box-shadow .18s ease; }
.card:hover { transform: perspective(700px) translateY(-4px) rotateX(3deg);
    box-shadow: 0 22px 40px rgba(0,0,0,.48), inset 0 1px 0 rgba(255,255,255,.12); }
.card .label { color: #9aa1c7; font-size: .82rem; text-transform: uppercase; letter-spacing: .08em; }
.card .value { font-size: 2.1rem; font-weight: 700; line-height: 1.25; }
.card .note { color: #b9bfdd; font-size: .9rem; }

.bar-row { display: flex; align-items: center; gap: 8px; margin-top: 7px; font-size: .85rem; }
.bar-row .name { width: 62px; color: #b9bfdd; }
.bar-row .track { flex: 1; height: 10px; border-radius: 6px; background: #0e1126;
    box-shadow: inset 0 1px 3px rgba(0,0,0,.6); overflow: hidden; }
.bar-row .fill { height: 100%; border-radius: 6px;
    box-shadow: inset 0 2px 2px rgba(255,255,255,.35), inset 0 -2px 3px rgba(0,0,0,.25); }
.bar-row .pct { width: 38px; text-align: right; }

.stButton > button { border-radius: 12px; font-weight: 600; border: 1px solid #454d8a;
    box-shadow: 0 5px 0 #0a0c1c; transition: transform .08s, box-shadow .08s; }
.stButton > button:active { transform: translateY(4px); box-shadow: 0 1px 0 #0a0c1c; }
</style>
"""


def hero(title, subtitle):
    return f'<div class="hero"><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>'


def stat_cards(cards):
    """cards: list of (label, value, note, colour)."""
    body = "".join(
        f'<div class="card" style="border-top:4px solid {colour}">'
        f'<div class="label">{escape(label)}</div>'
        f'<div class="value">{escape(value)}</div>'
        f'<div class="note">{escape(note)}</div></div>'
        for label, value, note, colour in cards)
    return f'<div class="grid">{body}</div>'


def prediction_cards(results, labels):
    """results: list of (model name, probabilities). One coloured card each."""
    cards = []
    for name, probs in results:
        best = labels[int(probs.argmax())]
        bars = "".join(
            f'<div class="bar-row"><span class="name">{escape(label)}</span>'
            f'<span class="track"><div class="fill" style="width:{p:.1%};'
            f'background:{EMOTION_COLOURS[label]}"></div></span>'
            f'<span class="pct">{p:.0%}</span></div>'
            for label, p in zip(labels, probs))
        cards.append(
            f'<div class="card" style="border-top:4px solid {EMOTION_COLOURS[best]}">'
            f'<div class="label">{escape(name)}</div>'
            f'<div class="value" style="color:{EMOTION_COLOURS[best]}">{escape(best)}</div>'
            f'<div class="note">{probs.max():.0%} confidence</div>{bars}</div>')
    return f'<div class="grid results">{"".join(cards)}</div>'
