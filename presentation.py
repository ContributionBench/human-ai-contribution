"""Regenerate the static chart and embedded dashboard data from the saved reports."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "docs" / "index.html"
CHART = ROOT / "assets" / "ranking.svg"
START = '<script id="dataset" type="application/json">'


def report(name):
    return json.loads((ROOT / "study" / "results" / f"{name}.json").read_bytes())


def dashboard():
    data = dict(
        probes=report("probe_value"),
        v=report("value")["evaluators"],
        r=report("repeat")["evaluators"],
        e=report("reference"),
        labels=report("label")["models"],
        prose=report("bridge")["models"],
    )
    page = PAGE.read_text(encoding="utf-8")
    before, tag, rest = page.partition(START)
    _, close, after = rest.partition("</script>")
    if not tag or not close or page.count(START) != 1:
        raise ValueError("Expected one dataset element")
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    return before + tag + payload.replace("<", "\\u003c") + close + after


def chart():
    scores = report("value")["evaluators"]
    rows = [("q3", "Qwen3 0.6B"), ("q25", "Qwen2.5 0.5B"), ("smol", "SmolLM2 360M")]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="980" height="336" viewBox="0 0 980 336" role="img" aria-labelledby="title desc">',
        '<title id="title">Does grading improve the ranking of disclosures?</title>',
        '<desc id="desc">H_TR minus pooling in ranking points. All three paired 95% intervals include zero.</desc>',
        '<rect width="980" height="336" fill="#f6f8f6" rx="14"/>',
        '<g fill="#193137" font-family="Arial, Helvetica, sans-serif">',
        '<text x="30" y="41" font-size="24" font-weight="bold">H_TR minus pooled likelihood</text>',
        '<text x="30" y="69" font-size="17" fill="#38585b">Ranking points · paired 95% intervals across 96 cases</text>',
        '<g font-size="15" fill="#445e61">',
        '<text x="218" y="107">Favors pooling</text>',
        '<text x="736" y="107" text-anchor="end">Favors H_TR</text>',
        '<text x="949" y="107" text-anchor="end">Gap [95% interval]</text></g>',
    ]

    def pos(points):
        return 440 + points * 74

    def fmt(value):
        return f"{100 * value:+.2f}".replace("-", "−")

    for tick in range(-3, 5):
        x = pos(tick)
        color = "#284c51" if tick == 0 else "#d3dfdb"
        svg.append(f'<path d="M{x} 122 V282" stroke="{color}" stroke-width="1.5"/>')
        svg.append(f'<text x="{x}" y="309" text-anchor="middle" font-size="16">{tick:+d}</text>' if tick else
                   f'<text x="{x}" y="309" text-anchor="middle" font-weight="bold" font-size="16">0</text>')
    for i, (key, label) in enumerate(rows):
        item = scores[key]["htr_minus"]["raw_full"]
        lo, hi = item["bootstrap95"]
        mean = item["mean"]
        x, a, b = (round(pos(100 * v), 2) for v in (mean, lo, hi))
        y = 148 + 54 * i
        svg.append(f'<text x="30" y="{y+6}" font-size="19" font-weight="bold">{label}</text>')
        svg.append(f'<path d="M{a} {y} H{b} M{a} {y-7}v14 M{b} {y-7}v14" stroke="#007466" stroke-width="3"/>')
        svg.append(f'<circle cx="{x}" cy="{y}" r="8" fill="#007466" stroke="#fff" stroke-width="2"/>')
        svg.append(f'<text x="949" y="{y+6}" text-anchor="end" font-size="17">{fmt(mean)} [{fmt(lo)}, {fmt(hi)}]</text>')
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    PAGE.write_text(dashboard(), encoding="utf-8", newline="\n")
    CHART.write_text(chart(), encoding="utf-8", newline="\n")
