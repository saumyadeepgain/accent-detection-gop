"""Generate a self-contained public-safe aggregate evidence page."""

import argparse
import html
import json
from pathlib import Path


def build(source, output):
    d = json.loads(Path(source).read_text())
    esc = html.escape

    def pct(v):
        return f"{100 * v:.2f}%"

    prior = d["baseline_reproduced"]
    new = d["selected_same_holdout"]
    fresh = d["fresh_five_label_stress"]
    labels = d["labels"]

    def stat(name, m, detail):
        lo, hi = m["wilson95"]
        return (
            f'<section class="stat"><p>{esc(name)}</p><strong>{pct(m["accuracy"])}</strong>'
            f"<p>{m['correct']}/{m['n']} correct</p>"
            f"<p>{esc(detail)} · 95% interval {pct(lo)}–{pct(hi)}</p></section>"
        )

    def matrix(m, title):
        head = "".join(f'<th scope="col">{esc(label)}</th>' for label in labels)
        rows = []
        for i, label in enumerate(labels):
            counts = m["confusion_matrix"][i]
            cols = "".join(
                f'<td class="{"correct" if i == j else ""}">{x}</td>' for j, x in enumerate(counts)
            )
            rows.append(
                f'<tr><th scope="row">{esc(label)}</th>{cols}<td>{m["support"][i]}</td></tr>'
            )
        return (
            f'<div class="tableholder" tabindex="0" aria-label="{esc(title)} scrollable table">'
            f"<table><caption>{esc(title)} — actual rows, predicted columns</caption>"
            f'<thead><tr><th scope="col">Archive group</th>{head}'
            f'<th scope="col">Support</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
        )

    selected = d["validation_selection"]
    counts = d["audit"]["split_record_counts"]
    neural = d.get("encoder_used_in_candidate_grid", False)
    stress_name = "Reserved stress cohort" if neural else "Fresh stress holdout"
    stress_text = (
        "The predeclared WavLM extension reuses the stress cohort already reported in the "
        "acoustic fallback; no holdout outcome shaped candidate rules."
        if neural
        else "The stress cohort was reserved before model selection."
    )
    train = [x + y for x, y in zip(counts["train_base"], counts["train_extra"], strict=True)]
    pp = new["accuracy"] - prior["accuracy"]
    hp = "improved" if pp > 0 else "did not improve" if pp == 0 else "decreased"
    model_desc = f"{selected['pool']}; {', '.join(selected['view'])}; {selected['model']}"
    rows = []
    for i, label in enumerate(labels):
        v = counts["validation"][i]
        b = counts["benchmark_test"][i]
        f = counts["fresh_test"][i]
        rows.append(
            f"<tr><th scope=row>{esc(label)}</th><td>{train[i]}</td>"
            f"<td>{v}</td><td>{b}</td><td>{f}</td></tr>"
        )
    table = "<tbody>" + "".join(rows) + "</tbody>"
    out = (
        Path(__file__)
        .with_name("evidence_template.html")
        .read_text()
        .format(
            baseline_card=stat("Reproduced prior baseline", prior, "Same original 72"),
            selected_card=stat("Frozen selected model", new, "Same original 72"),
            stress_card=stat(stress_name, fresh, "Five true labels; six predictions"),
            delta_pp=pp * 100,
            mcnemar_p=d["paired"]["mcnemar_exact_two_sided_p"],
            stress_description=esc(stress_text),
            candidate_count=d["candidate_count"],
            encoder_text=" including frozen WavLM features" if neural else "",
            model_description=esc(model_desc),
            validation_f1=selected["macro_f1"],
            benchmark_f1=new["macro_f1_on_present_labels"],
            training_count=sum(train),
            benchmark_matrix=matrix(new, "Original benchmark"),
            stress_matrix=matrix(fresh, "Reserved stress — no Korean support"),
            limit_items="".join(f"<li>{esc(item)}</li>" for item in d["limits"]),
            hp=hp,
            table=table,
        )
    )
    Path(output).write_text(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("metrics")
    p.add_argument("html")
    a = p.parse_args()
    build(a.metrics, a.html)
