"""Dependency-free HTML table and SVG AUC chart."""
from html import escape


def render_report(output, summaries, config):
    demo = config.get("purpose") == "synthetic-smoke-test"
    title = ("SYNTHETIC DEMO — NOT RESEARCH RESULTS" if demo else
             "PRELIMINARY PILOT — Deepfake robustness" if config.get("purpose") == "research-pilot"
             else "Deepfake robustness experiment")
    columns = ["detector", "level", "condition", "n", "auc", "auc_delta",
               "missed_fake_rate", "false_positive_rate", "threshold"]
    def fmt(value):
        return f"{value:.4f}" if isinstance(value, float) else escape(str(value))
    table = "<tr>" + "".join(f"<th>{c}</th>" for c in columns) + "</tr>"
    for row in summaries:
        table += "<tr>" + "".join(f"<td>{fmt(row[c])}</td>" for c in columns) + "</tr>"
    video = [r for r in summaries if r["level"] == "video"]
    height = 50 + len(video) * 32
    chart = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 {height}" role="img" aria-label="Video AUC by detector and condition">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<text x="300" y="20" fill="#111">Video AUC (bar scale 0 to 1)</text>']
    for index, row in enumerate(video):
        y = 35 + index * 32
        short_name = row["detector"] if len(row["detector"]) <= 19 else row["detector"][:16] + "..."
        label = escape(short_name + " / " + row["condition"])
        full_label = escape(row["detector"] + " / " + row["condition"])
        chart.extend([f'<text x="8" y="{y+17}" fill="#111" font-size="13"><title>{full_label}</title>{label}</text>',
                      f'<rect x="300" y="{y}" width="500" height="22" fill="#eef2f5"/>',
                      f'<rect x="300" y="{y}" width="{500*row["auc"]}" height="22" fill="#147d92"/>',
                      f'<text x="815" y="{y+17}" fill="#111">{row["auc"]:.3f}</text>'])
    chart.append('</svg>')
    svg = "\n".join(chart)
    (output / "auc.svg").write_text(svg)
    html = f'''<!doctype html><html lang="en"><meta charset="utf-8">
<title>{title}</title><style>body{{font:15px system-ui;max-width:1200px;margin:40px auto;padding:20px;color:#172e3b}}
table{{border-collapse:collapse;width:100%}}td,th{{padding:9px;border-bottom:1px solid #ddd;text-align:left}}
th{{background:#edf5f7}}svg{{width:100%}}.notice{{padding:18px;background:#fff2ce}}</style>
<h1>{title}</h1><p class="notice">Thresholds are calibrated on baseline validation only, separately at frame and video level.
Each detector uses complete test videos across all conditions. See excluded_videos.csv and failures.csv for attrition.</p>
{svg}<h2>Paired test results</h2><table>{table}</table>
<p>Delta = edited minus baseline. AUC loss is a negative delta; error-rate increases are positive.
summary.csv includes 95% percentile intervals from paired source-group resampling and valid replicate counts.
Intervals condition on fixed validation thresholds. Detector cohorts may differ if failures differ.</p></html>'''
    (output / "report.html").write_text(html)
