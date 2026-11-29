"""Draw training-scale sensitivity using Python and ReportLab.

The repository layout supplies the frozen input. To build elsewhere, pass
--input path/to/scale-points.csv and, optionally, --output path/to/F02-scale.pdf.
"""

import argparse
import csv
from pathlib import Path
from statistics import mean

import reportlab
from reportlab.lib.colors import HexColor, white
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


HERE = Path(__file__).resolve().parent
SIZES = (160, 800, 2000)
CENTRES = (60, 178, 296)
STYLES = {
    'NB': (-15, '#225579', ()),
    'LR': (0, '#9C4A18', (6, 3)),
    'SVM': (15, '#236452', (5, 2, 1, 2)),
}
INK, MUTED, GRID = '#202830', '#4C5358', '#DBDFE1'
WIDTH, HEIGHT = 122.002 * mm, 242
LEFT, RIGHT = 32, WIDTH - 12


def read_points(input_path):
    with input_path.open(encoding='utf-8-sig', newline='') as source:
        rows = list(csv.DictReader(source))
    points = {}
    baselines = {}
    for row in rows:
        size, method = int(row['size']), row['method']
        if method == 'baseline':
            if size in baselines or row['model_id'] != 'baseline-all-ham':
                raise ValueError(f'Invalid baseline row at size {size}')
            baselines[size] = row
        else:
            seeds = points.setdefault((size, method), {})
            if not row['seed'] or row['seed'] in seeds:
                raise ValueError(f'Missing or duplicate seed in {size}/{method}')
            seeds[row['seed']] = row
    required = {(size, method) for size in SIZES for method in STYLES}
    if points.keys() != required or set(baselines) != set(SIZES):
        raise ValueError('Incomplete method or scale coverage in the frozen figure data')
    expected_seeds = {'20261120', '20261121', '20261122'}
    if any(set(group) != expected_seeds for group in points.values()):
        raise ValueError('This figure requires the same three observed draws per group')
    return points, baselines


def label(c, x, y, text, size, *, bold=False, anchor='left', color=INK):
    c.setFillColor(HexColor(color))
    c.setFont('VeraBold' if bold else 'Vera', size)
    draw = {'left': c.drawString, 'center': c.drawCentredString, 'right': c.drawRightString}
    draw[anchor](x, y, text)


def stroke(c, color, width, dash=()):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.setDash(list(dash))


def marker(c, method, x, y):
    _, color, _ = STYLES[method]
    stroke(c, color, 1.15)
    c.setFillColor(white)
    if method == 'NB':
        c.circle(x, y, 2.4, fill=1)
    elif method == 'LR':
        c.rect(x - 2.15, y - 2.15, 4.3, 4.3, fill=1)
    else:
        path = c.beginPath()
        path.moveTo(x, y + 2.8)
        path.lineTo(x + 2.7, y - 1.4)
        path.lineTo(x - 2.7, y - 1.4)
        path.close()
        c.drawPath(path, fill=1)


def draw_legend(c):
    y = 233
    for method, x in zip(STYLES, (10, 77, 140)):
        _, color, dash = STYLES[method]
        stroke(c, color, 1.25, dash)
        c.line(x, y, x + 22, y)
        marker(c, method, x + 11, y)
        label(c, x + 27, y - 3, method, 8.5)
    stroke(c, '#686B6E', 0.72, (2, 2))
    c.line(217, y, 239, y)
    label(c, 244, y - 3, 'All-ham baseline', 8.5)


def panel(c, points, baselines, column, title, population, bottom, ticks):
    top = bottom + 74

    def y(value):
        return bottom + value / ticks[-1] * (top - bottom)

    label(c, 10, top + 8.5, title, 9.5, bold=True)
    label(c, RIGHT, top + 8.5, population, 8.0, anchor='right', color=MUTED)
    baseline_values = {float(row[column]) for row in baselines.values()}
    if len(baseline_values) != 1:
        raise ValueError(f'Inconsistent all-ham baseline for {column}')
    reference = baseline_values.pop()
    for tick in ticks:
        label(c, LEFT - 5, y(tick) - 2.7, f'{tick:g}', 8.0, anchor='right', color=MUTED)
        if tick != reference:
            stroke(c, GRID, 0.5)
            c.line(LEFT, y(tick), RIGHT, y(tick))
    stroke(c, '#686B6E', 0.72, (2, 2))
    c.line(LEFT, y(reference), RIGHT, y(reference))
    series = {}
    for method, (offset, color, dash) in STYLES.items():
        data = []
        for size, centre in zip(SIZES, CENTRES):
            values = [float(row[column]) for row in points[size, method].values()]
            data.append((centre + offset, y(mean(values)), y(min(values)), y(max(values))))
        series[method] = data
        stroke(c, color, 1.2, dash)
        for first, second in zip(data, data[1:]):
            c.line(first[0], first[1], second[0], second[1])

    for method, data in series.items():
        _, color, _ = STYLES[method]
        for x, centre_y, low, high in data:
            stroke(c, color, 0.98)
            c.line(x, low, x, high)
            # Each cap extends beyond the central marker, including at zero.
            for end in (low, high):
                c.line(x - 5.1, end, x + 5.1, end)
            marker(c, method, x, centre_y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--output', type=Path, default=HERE / 'F02-scale.pdf')
    args = parser.parse_args()
    font_dir = Path(reportlab.__file__).parent / 'fonts'
    pdfmetrics.registerFont(TTFont('Vera', str(font_dir / 'Vera.ttf')))
    pdfmetrics.registerFont(TTFont('VeraBold', str(font_dir / 'VeraBd.ttf')))
    c = Canvas(str(args.output), pagesize=(WIDTH, HEIGHT),
               initialFontName='Vera', invariant=1, pageCompression=1)
    c.setTitle('Training size and classification errors')
    c.setAuthor('')
    c.setCreator('')
    c.setProducer('')
    input_path = args.input or HERE / '../../../../../analysis/sms-formal-001/scale-points.csv'
    points, baselines = read_points(input_path)
    draw_legend(c)
    panel(c, points, baselines, 'fpr_pct', 'Actual ham blocked (%)', '876 ham', 129,
          (0, 0.5, 1, 1.5, 2))
    panel(c, points, baselines, 'fnr_pct', 'Actual spam missed (%)', '130 spam', 29,
          (0, 25, 50, 75, 100))
    for size, centre in zip(SIZES, CENTRES):
        label(c, centre, 16, f'{size:,}', 8.0, anchor='center', color=MUTED)
    label(c, (LEFT + RIGHT) / 2, 4, 'Training size (three discrete settings)', 8.5, anchor='center')
    c.showPage()
    c.save()


if __name__ == '__main__':
    main()
