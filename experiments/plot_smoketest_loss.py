from __future__ import annotations

import csv
from pathlib import Path


root = Path(__file__).parent
with (root / "smoketest_rope_loss.csv").open() as f:
    rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]

width, height = 1000, 700
left, right = 82, 950
loss_top, loss_bottom = 105, 475
lr_top, lr_bottom = 550, 645


def x(step: float) -> float:
    return left + (step / 500) * (right - left)


def y_loss(value: float) -> float:
    return loss_bottom - (value - 4.5) / (8.0 - 4.5) * (loss_bottom - loss_top)


def y_lr(value: float) -> float:
    return lr_bottom - value / 0.0003 * (lr_bottom - lr_top)


def points(field: str, transform) -> str:
    return " ".join(f"{x(row['step']):.1f},{transform(row[field]):.1f}" for row in rows)


svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">']
svg += ['<rect width="100%" height="100%" fill="#FAFAFA"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#27272A}.small{font-size:13px;fill:#666}.tick{font-size:12px;fill:#666}.axis{stroke:#777;stroke-width:1}.grid{stroke:#DDD;stroke-width:1}</style>',
        '<text x="82" y="38" font-size="24" font-weight="700">Smoke-test RoPE BPE LM: Loss During Training</text>',
        '<text x="82" y="63" class="small">TinyStories 5 MB train / 1 MB validation · 605,664 parameters · 500 steps</text>']

for value in (4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8):
    yy = y_loss(value)
    svg += [f'<line x1="{left}" y1="{yy:.1f}" x2="{right}" y2="{yy:.1f}" class="grid"/>',
            f'<text x="70" y="{yy+4:.1f}" text-anchor="end" class="tick">{value:g}</text>']
for step in range(0, 501, 100):
    xx = x(step)
    svg += [f'<line x1="{xx:.1f}" y1="{lr_bottom}" x2="{xx:.1f}" y2="{lr_bottom+5}" class="axis"/>',
            f'<text x="{xx:.1f}" y="{lr_bottom+22}" text-anchor="middle" class="tick">{step}</text>']

svg += [f'<line x1="{left}" y1="{loss_top}" x2="{left}" y2="{loss_bottom}" class="axis"/>',
        f'<line x1="{left}" y1="{loss_bottom}" x2="{right}" y2="{loss_bottom}" class="axis"/>',
        f'<polyline points="{points("train_loss", y_loss)}" fill="none" stroke="#2563A6" stroke-width="3"/>',
        f'<polyline points="{points("validation_loss", y_loss)}" fill="none" stroke="#D97706" stroke-width="3"/>']
for row in rows:
    svg += [f'<circle cx="{x(row["step"]):.1f}" cy="{y_loss(row["train_loss"]):.1f}" r="3" fill="#2563A6"/>',
            f'<rect x="{x(row["step"])-3:.1f}" y="{y_loss(row["validation_loss"])-3:.1f}" width="6" height="6" fill="#FAFAFA" stroke="#D97706" stroke-width="2"/>']
svg += ['<line x1="690" y1="86" x2="720" y2="86" stroke="#2563A6" stroke-width="3"/><text x="728" y="91" font-size="14">Train loss</text>',
        '<line x1="820" y1="86" x2="850" y2="86" stroke="#D97706" stroke-width="3"/><text x="858" y="91" font-size="14">Validation loss</text>',
        '<text x="22" y="300" transform="rotate(-90 22 300)" font-size="14">Cross-entropy loss</text>',
        f'<text x="{x(500)-8:.1f}" y="{y_loss(4.8327)-15:.1f}" text-anchor="end" font-size="13" font-weight="700" fill="#D97706">Final validation loss: 4.8327</text>']

lr_points = points("learning_rate", y_lr)
area_points = f"{left},{lr_bottom} {lr_points} {right},{lr_bottom}"
svg += [f'<polygon points="{area_points}" fill="#D1D5DB" fill-opacity="0.55"/>',
        f'<polyline points="{lr_points}" fill="none" stroke="#6B7280" stroke-width="3"/>',
        f'<line x1="{left}" y1="{lr_top}" x2="{left}" y2="{lr_bottom}" class="axis"/>',
        f'<line x1="{left}" y1="{lr_bottom}" x2="{right}" y2="{lr_bottom}" class="axis"/>',
        '<text x="22" y="620" transform="rotate(-90 22 620)" font-size="14">Learning rate</text>',
        '<text x="516" y="692" text-anchor="middle" font-size="14">Training step</text>',
        '<text x="70" y="554" text-anchor="end" class="tick">3e-4</text>',
        '<text x="70" y="649" text-anchor="end" class="tick">0</text>',
        '</svg>']

output = root / "smoketest_rope_loss_curve.svg"
output.write_text("".join(svg), encoding="utf-8")
print(output)
