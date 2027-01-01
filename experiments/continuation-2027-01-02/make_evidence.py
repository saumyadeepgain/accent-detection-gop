"""Generate a self-contained public-safe aggregate evidence page."""
import argparse,json,html
from pathlib import Path

def build(source,output):
    d=json.loads(Path(source).read_text())
    esc=html.escape
    pct=lambda v:f"{100*v:.2f}%"
    prior=d["baseline_reproduced"];new=d["selected_same_holdout"];fresh=d["fresh_five_label_stress"];labels=d["labels"]
    def stat(name,m,detail):
        lo,hi=m["wilson95"]
        return f'<section class="stat"><p>{esc(name)}</p><strong>{pct(m["accuracy"])}</strong><p>{m["correct"]}/{m["n"]} correct</p><p>{esc(detail)} · 95% interval {pct(lo)}–{pct(hi)}</p></section>'
    def matrix(m,title):
        head=''.join(f'<th scope="col">{esc(l)}</th>' for l in labels)
        rows=[]
        for i,l in enumerate(labels):
            counts=m["confusion_matrix"][i]
            cols=''.join(f'<td class="{"correct" if i==j else ""}">{x}</td>' for j,x in enumerate(counts))
            rows.append(f'<tr><th scope="row">{esc(l)}</th>{cols}<td>{m["support"][i]}</td></tr>')
        return f'<div class="tableholder" tabindex="0" aria-label="{esc(title)} scrollable table"><table><caption>{esc(title)} — actual rows, predicted columns</caption><thead><tr><th scope="col">Archive group</th>{head}<th scope="col">Support</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    selected=d["validation_selection"];counts=d["audit"]["split_record_counts"];neural=d.get("encoder_used_in_candidate_grid",False);stress_name="Reserved stress cohort" if neural else "Fresh stress holdout";stress_text="The predeclared WavLM extension reuses the stress cohort already reported in the acoustic fallback; no holdout outcome shaped candidate rules." if neural else "The stress cohort was reserved before model selection."
    train=[x+y for x,y in zip(counts["train_base"],counts["train_extra"])]
    pp=new["accuracy"]-prior["accuracy"]
    hp="improved" if pp>0 else "did not improve" if pp==0 else "decreased"
    model_desc=f'{selected["pool"]}; {", ".join(selected["view"])}; {selected["model"]}'
    table=f'<tbody>{"".join(f"<tr><th scope=row>{esc(l)}</th><td>{train[i]}</td><td>{counts['validation'][i]}</td><td>{counts['benchmark_test'][i]}</td><td>{counts['fresh_test'][i]}</td></tr>" for i,l in enumerate(labels))}</tbody>'
    out=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Speech archive · controlled evaluation</title>
<style>
:root{{--ink:#102d31;--muted:#456467;--paper:#f7f9f8;--accent:#005e61;--line:#c3d8d3}}*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 system-ui,sans-serif}}main{{max-width:1120px;padding:clamp(18px,4vw,60px);margin:auto}}header{{border-bottom:1px solid var(--line);padding-bottom:24px}}.eyebrow{{font-size:.8rem;font-weight:750;color:var(--accent);letter-spacing:.15em;text-transform:uppercase}}h1{{font-size:clamp(2rem,5vw,3.7rem);line-height:1.05;letter-spacing:-.05em;margin:.3em 0}}p{{margin:.45em 0}}.status{{display:inline-block;border:1px solid #8ab6ac;border-radius:40px;padding:.2em .7em;color:#005452;font-weight:650}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,230px),1fr));gap:14px;margin:24px 0}}.stat{{background:white;border:1px solid var(--line);border-radius:14px;padding:18px;min-height:160px}}.stat strong{{display:block;font-size:2.2rem;color:var(--accent)}}.stat p:last-child{{color:var(--muted);font-size:.85rem}}.callout{{background:#e6f2ed;border-left:4px solid var(--accent);padding:20px;margin:24px 0}}section.block{{padding:24px 0;border-bottom:1px solid var(--line)}}h2{{font-size:1.45rem}}.tableholder{{overflow-x:auto;padding:5px}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;background:white;white-space:nowrap}}caption{{text-align:left;font-weight:700;padding:10px 0}}th,td{{border:1px solid var(--line);padding:10px;text-align:right}}th:first-child{{text-align:left}}th{{background:#e4eeeb}}td.correct{{background:#c5e6da;font-weight:700}}a{{color:var(--accent)}}.tableholder:focus-visible,a:focus-visible{{outline:3px solid #128789;outline-offset:3px}}footer{{font-size:.88rem;color:var(--muted);padding:20px 0}}
</style></head><body><main><header><div class="eyebrow">Portfolio / Acoustic research / evidence-first</div><span class="status">Private academic benchmark</span><h1>Speech archive, measured.</h1><p>Reused six-label test and predeclared five-covered-label stress cohort. A dataset-group classifier, not a personal identity or proficiency assessor.</p></header>
<div class="grid">{stat("Reproduced prior baseline",prior,"Same original 72")}{stat("Frozen selected model",new,"Same original 72")}{stat(stress_name,fresh,"Five true labels; six predictions")}</div>
<div class="callout"><strong>What changed</strong><p>Same-benchmark accuracy {hp}: {pp*100:+.2f} percentage points; paired exact McNemar p={d["paired"]["mcnemar_exact_two_sided_p"]:.3f}. A small reused benchmark does not establish generalization. Stress test has no Korean examples (all 52 available were included in the earlier split). {esc(stress_text)}</p></div>
<section class="block"><h2>Locked selection</h2><p>Compared {d["candidate_count"]} predefined candidates{" including frozen WavLM features" if neural else ""} using the 48-entry validation set only. Selected {esc(model_desc)}. Validation macro-F1 {selected["macro_f1"]:.3f}; fixed benchmark macro-F1 {new["macro_f1_on_present_labels"]:.3f}. Training pool was original 192 or expanded {sum(train)} records. No test-set fitting or threshold tuning.</p></section>
<section class="block"><h2>Population and split</h2><p>One recording entry is one group unit. Exact waveform duplicate checks passed. Filename is a proxy, not independent speaker identity verification.</p><div class="tableholder" tabindex="0" aria-label="Dataset split table"><table><thead><tr><th scope="col">Archive group</th><th scope="col">Expanded training</th><th scope="col">Validation</th><th scope="col">Original test</th><th scope="col">Fresh test</th></tr></thead>{table}</table></div></section>
<section class="block"><h2>Where predictions fail</h2>{matrix(new,"Original benchmark")}{matrix(fresh,"Reserved stress — no Korean support")}</section>
<section class="block"><h2>Evidence boundaries</h2><ul>{"".join(f"<li>{esc(s)}</li>" for s in d["limits"])}</ul><p>Source: <a href="https://accent.gmu.edu/about/">George Mason University Speech Accent Archive</a> (CC BY-NC-SA 4.0). No audio, individual data, filenames or model weights are provided by this page.</p></section>
<footer>Offline aggregate evidence · no uploads, tracking or remote inference · January 2027.</footer></main></body></html>'''
    Path(output).write_text(out)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("metrics");p.add_argument("html");a=p.parse_args();build(a.metrics,a.html)
