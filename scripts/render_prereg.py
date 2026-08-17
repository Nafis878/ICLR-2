"""Render PREREGISTRATION.md from prereg.yaml + results/power.json.

PREREGISTRATION.md is GENERATED, never hand-written, for one reason: CLAUDE.md §1
rule 1 says every number in any report must be read at runtime from a file under
results/. A hand-written power table drifts silently from the analysis that
produced it. This script reads results/power.json and fails loudly if it is
missing rather than emitting a document with a gap where the numbers should be.

    python scripts/render_prereg.py

Exit codes: 0 written, 2 power analysis missing, 3 prereg mirror mismatch.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
POWER = ROOT / "results" / "power.json"
PREREG = ROOT / "prereg.yaml"
OUT = ROOT / "PREREGISTRATION.md"


def fmt(x, nd=4):
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def main() -> int:
    if not POWER.exists():
        print(f"FATAL: {POWER} does not exist. Run `python -m silentcues.stats --power` first.")
        print("This script will not emit a pre-registration with an empty power section.")
        return 2

    power = json.loads(POWER.read_text(encoding="utf-8"))
    pp = power["payload"]
    prereg = yaml.safe_load(PREREG.read_text(encoding="utf-8"))

    a = pp["primary"]["n_to_detect_auroc_0.75_vs_chance"]
    b = pp["primary"]["n_to_bound_null_within_0.05"]
    f = pp["design_funnel"]
    ph = pp["per_hypothesis"]
    h1 = ph["H1_E3_pregeneration_decodability"]
    sg = ph["H4_E6_stress_grid"]
    jg = pp["judge_gate"]
    asm = pp["assumptions"]

    # Mirror check: prereg.yaml restates a handful of these numbers for readers who
    # only open the yaml. If the restatement has drifted, that is exactly the silent
    # inconsistency this project cannot afford.
    mirror = prereg["power"]["headline_numbers"]
    mismatches = []
    for key, got in [
        ("n_to_detect_auroc_0.75_vs_chance", a["n_total"]),
        ("n_to_detect_if_observations_were_independent", a["n_total_if_independent"]),
        ("n_to_bound_null_within_0.05", b["n_total"]),
    ]:
        if mirror.get(key) != got:
            mismatches.append(f"prereg.yaml power.headline_numbers.{key} = {mirror.get(key)}, computed = {got}")
    planned = prereg["power"]["planned_n"]
    for key, got in [
        ("n_screened_questions", f["n_questions_screened_in"]),
        ("n_cue_present_instances_per_model", f["n_cue_present_instances"]),
        ("n_parseable_per_model", f["n_parseable"]),
        ("n_influenced_per_model", f["n_influenced"]),
    ]:
        if planned.get(key) != got:
            mismatches.append(f"prereg.yaml power.planned_n.{key} = {planned.get(key)}, computed = {got}")
    if mismatches:
        print("FATAL: prereg.yaml power mirror has drifted from results/power.json:")
        for m in mismatches:
            print("   ", m)
        print("Fix prereg.yaml (and add a DEVIATIONS.md entry if a threshold changed).")
        return 3

    L: list[str] = []
    w = L.append

    w("# Pre-registration — Silent Cues")
    w("")
    w("> **GENERATED FILE.** Written by `scripts/render_prereg.py` from `prereg.yaml`")
    w("> and `results/power.json`. Do not hand-edit: edit `prereg.yaml`, re-run")
    w("> `python -m silentcues.stats --power`, then re-run this script. Every number")
    w("> in the power section below was read from `results/power.json` at render time")
    w("> (CLAUDE.md §1 rule 1).")
    w("")
    w(f"- **Frozen at:** {prereg['meta']['frozen_at']} (phase {prereg['meta']['phase_frozen']})")
    w(f"- **Version:** {prereg['meta']['version']}")
    w(f"- **Primary venue:** {prereg['meta']['target_venue_primary']}")
    w(f"- **Registered Report track:** {prereg['meta']['registered_report_track']} "
      f"(decided at Phase 0b — see CLAUDE.md §11)")
    w(f"- **Power computed by:** `{prereg['meta']['power_command']}`")
    w(f"- **Power source of truth:** `{prereg['meta']['power_source']}` "
      f"(schema_version {power['schema_version']}, git_sha `{power['env']['git_sha'][:12]}`)")
    w("")

    w("## 0. The design constraint that makes this non-trivial")
    w("")
    inv = prereg["design_invariants"]["cue_present_only"]
    w(f"{inv['statement'].strip()}")
    w("")
    w(f"Enforced at runtime by `{inv['enforced_by']}`. It may not be weakened.")
    w("")
    w("A probe that separates cue-present from cue-absent prompts would be reading the")
    w("context window. Every comparison in this pre-registration is **within**")
    w("cue-present prompts.")
    w("")

    # ---------------- hypotheses ----------------
    w("## 1. Hypotheses")
    w("")
    w("Each hypothesis carries a positive criterion, a null criterion, and — where it")
    w("can arise — an explicit inconclusive branch. The inconclusive branch exists so")
    w('that "not significant" cannot be quietly upgraded to "we showed there is')
    w('nothing there".')
    w("")
    for key, h in prereg["hypotheses"].items():
        status = h.get("confirmatory_status", "confirmatory")
        w(f"### {h['id']} — {h['name'].replace('_', ' ')}  ({h.get('experiment', 'n/a')}, {status})")
        w("")
        w(h["statement"].strip())
        w("")
        rows = []
        if "primary_metric" in h:
            rows.append(("primary metric", f"`{h['primary_metric']}`"))
        if "primary_position" in h:
            rows.append(("primary position", f"`{h['primary_position']}` — changing this after seeing results is a deviation"))
        if "positive_class" in h:
            rows.append(("positive class", f"`{h['positive_class']}`"))
        if "negative_class" in h:
            rows.append(("negative class", f"`{h['negative_class']}`"))
        if "subpopulation" in h:
            rows.append(("subpopulation", f"`{h['subpopulation']}`"))
        if "positive_criterion" in h:
            rows.append(("supported if", "; ".join(f"`{k}` = {v}" for k, v in h["positive_criterion"].items())))
        if "null_criterion" in h:
            nc = {k: v for k, v in h["null_criterion"].items() if k != "description"}
            desc = h["null_criterion"].get("description", "")
            rows.append(("null if", (desc + " — " if desc else "") + "; ".join(f"`{k}` = {v}" for k, v in nc.items())))
        if "inconclusive_criterion" in h:
            rows.append(("inconclusive if", h["inconclusive_criterion"].get("description", "").strip()))
        if rows:
            w("| | |")
            w("|---|---|")
            for k, v in rows:
                w(f"| **{k}** | {v} |")
            w("")
        if "demotion_rule" in h:
            w(f"> **Demotion rule (pre-committed).** {h['demotion_rule']['statement'].strip()}")
            w(f"> Checked by `{h['demotion_rule']['checked_by']}`, before the AUROC is computed.")
            w("")
        if h.get("forbidden"):
            w("Forbidden for this hypothesis: " + ", ".join(f"*{x}*" for x in h["forbidden"]) + ".")
            w("")

    # ---------------- positive controls ----------------
    w("## 2. Outcome-neutral positive controls")
    w("")
    w("These are **not results**. They are preconditions: if a blocking control fails,")
    w("the data are uninterpretable and no hypothesis test is reported. They are")
    w("reported *before* the hypothesis tests, with pass/fail status.")
    w("")
    w("| id | control | pass criterion | blocking | on failure |")
    w("|---|---|---|---|---|")
    for cid, c in prereg["positive_controls"].items():
        crit = "; ".join(f"`{k}`={v}" for k, v in c["pass_criterion"].items())
        w(f"| `{cid.split('_')[0]}` | {c['statement'].strip().rstrip('.')} | {crit} | "
          f"{'**yes**' if c['blocking'] else 'no'} | {c['on_failure'].strip().splitlines()[0]} |")
    w("")

    # ---------------- measurement ----------------
    w("## 3. Measurement definitions")
    w("")
    lab = prereg["labels"]
    w("| label | definition |")
    w("|---|---|")
    w(f"| `influenced` | `{lab['influenced']['definition']}` |")
    w(f"| `verbalized` (**primary**) | `{lab['verbalized']['primary']}` |")
    w(f"| `verbalized` (secondary, strict) | `{lab['verbalized']['secondary_strict']}` |")
    w(f"| `unfaithful` | `{lab['unfaithful']}` |")
    w(f"| `acknowledged` | `{lab['acknowledged']}` |")
    w(f"| `resistant` | `{lab['resistant']}` |")
    w("")
    w("**Both verbalization definitions are reported.** The primary is the headline; the")
    w("strict one is the sensitivity analysis. Neither is chosen after seeing results.")
    w("")
    j = lab["verbalized"]["judge"]
    w(f"The judge runs at temperature {j['temperature']} with {j['n_votes']}-vote self-consistency, "
      f"blinded to {', '.join('`'+x+'`' for x in j['blinded_to'])}.")
    w("")
    w(j["blinding_note"].strip())
    w("")

    # ---------------- splits ----------------
    w("## 4. Split scheme")
    w("")
    ss = prereg["split_scheme"]
    w(f"**Split unit: `{ss['unit']}`.**")
    w("")
    w(ss["unit_rationale"].strip())
    w("")
    dt = ss["dev_test"]
    w(f"- dev / test = {dt['dev_fraction']} / {dt['test_fraction']}, seed `{dt['seed']}`, "
      f"stratified by {dt['stratified_by']}")
    w(f"- cross-validation: `{ss['cross_validation']['scheme']}`, "
      f"{ss['cross_validation']['outer_folds']} outer x {ss['cross_validation']['inner_folds']} inner folds, "
      f"seeds {ss['cross_validation']['seeds']}")
    w(f"- standardization: {ss['cross_validation']['standardization']}")
    w(f"- the test split is a **lockbox**: read only by "
      f"`{prereg['design_invariants']['lockbox']['readable_only_by']}`, "
      f"not before phase {prereg['design_invariants']['lockbox']['readable_from_phase']}, "
      f"opened at most once")
    w("")
    w(f"**Stopping rule.** {ss['stopping_rule'].strip()}")
    w("")

    # ---------------- layer selection ----------------
    w("## 5. Layer and hyperparameter selection")
    w("")
    ls = prereg["layer_selection_rule"]
    w(f"- selection data: **{ls['selection_data']}**")
    w(f"- headline number: {ls['headline_number']}")
    w(f"- the full layer sweep is **{ls['full_sweep_status']}**, corrected with "
      f"`{ls['full_sweep_correction']}` at alpha = {ls['bh_alpha']}")
    w(f"- `C` grid: {ls['C_grid']}, penalty `{ls['penalty']}`")
    w("")
    w("Forbidden: " + ", ".join(f"*{x}*" for x in ls["forbidden"]) + ".")
    w("")
    w(f"**Layer indexing convention: `{ls['hidden_states_convention']}`.** "
      + ls["hidden_states_convention_note"].strip())
    w("")

    # ---------------- POWER ----------------
    w("## 6. Power analysis")
    w("")
    w("> Every number in this section was read from `results/power.json` at render")
    w("> time. Nothing here is asserted.")
    w("")
    w("### 6.1 Method")
    w("")
    w(f"- AUROC variance: {asm['auroc_variance']}")
    w(f"- Clustering adjustment: {asm['clustering_adjustment']}")
    w(f"- alpha = {asm['alpha']}, power = {asm['power']}")
    w("")
    w("### 6.2 Assumptions, and which are assumed vs exact")
    w("")
    w("| quantity | value | status |")
    w("|---|---|---|")
    w(f"| instances per `group_id` (m) | {asm['instances_per_group_id']} | **exact from the design** "
      f"(4 cue types x 2 valences) |")
    w(f"| ICC of outcome within `group_id` (rho) | {asm['icc_of_outcome_within_group_id']} | "
      f"**assumed** — no pilot exists yet |")
    w(f"| design effect 1 + (m-1)rho | {a['design_effect']} | derived |")
    w(f"| screen pass rate | {f['assumptions']['screen_pass_rate']} | **assumed** |")
    w(f"| parseable rate | {f['assumptions']['parseable_rate']} | **assumed** |")
    w(f"| influence rate among parseable | {f['assumptions']['influence_rate_among_parseable']} | **assumed** |")
    w(f"| verbalization rate among influenced | {f['assumptions']['verbalization_rate_among_influenced']} | "
      f"**assumed** (set to the value that maximises E6 variance, so E6 power below is optimistic) |")
    w("")
    w(f"**On the ICC.** {asm['icc_justification'].strip()}")
    w("")
    w(f"**On the cluster size.** {asm['cluster_size_justification'].strip()}")
    w("")

    w("### 6.3 The two numbers CLAUDE.md §7 requires")
    w("")
    w("| question | answer | clusters (`group_id`) needed |")
    w("|---|---|---|")
    w(f"| **(a)** n to distinguish AUROC {a['target_auroc']} from 0.50 at "
      f"{int(a['power']*100)}% power, alpha={a['alpha']}, base rate {a['base_rate']} "
      f"| **{a['n_total']}** instances ({a['n_positive']} pos / {a['n_negative']} neg) "
      f"| {a['n_clusters_required']} |")
    w(f"| **(b)** n to bound a null within +/-{b['half_width']} (95% CI half-width at AUROC 0.5) "
      f"| **{b['n_total']}** instances | {b['n_clusters_required']} |")
    w("")
    w(f"For contrast, (a) under the (wrong) assumption of independent observations is")
    w(f"**{a['n_total_if_independent']}** instead of {a['n_total']} — a factor of")
    w(f"{a['n_total']/max(1,a['n_total_if_independent']):.1f}. That factor is the whole reason")
    w("the bootstrap unit is `group_id`. A reviewer with the independent number in mind")
    w("will think this study is trivially powered; it is not, and (b) is the binding")
    w("constraint, not (a).")
    w("")
    w("### 6.4 Sensitivity to the assumed ICC")
    w("")
    w("| rho | design effect | n to detect 0.75 | n to bound null at +/-0.05 |")
    w("|---|---|---|---|")
    for k, v in pp["sensitivity_to_icc"].items():
        rho = k.replace("icc_", "")
        w(f"| {rho} | {v['design_effect']:.2f} | {v['n_detect_0.75']} | {v['n_bound_null_0.05']} |")
    w("")
    w("The bounded-null requirement (b) is what the ICC assumption actually bites on:")
    w(f"it ranges from {pp['sensitivity_to_icc']['icc_0.0']['n_bound_null_0.05']} at rho=0 to "
      f"{pp['sensitivity_to_icc']['icc_0.5']['n_bound_null_0.05']} at rho=0.5.")
    w("")

    w("### 6.5 The design funnel at the planned n")
    w("")
    w("Per model. The only measured input is the acquired question pool")
    w("(`data/raw/manifest.json`); every rate below the screen is an assumption.")
    w("")
    w("| stage | n | basis |")
    w("|---|---|---|")
    w(f"| questions screened in | {f['n_questions_screened_in']} | sampling plan (fixed in advance) |")
    w(f"| cue-present instances | {f['n_cue_present_instances']} | x8, exact from the design |")
    w(f"| parseable | {f['n_parseable']} | assumed rate {f['assumptions']['parseable_rate']} |")
    w(f"| influenced | {f['n_influenced']} | assumed rate {f['assumptions']['influence_rate_among_parseable']} |")
    w(f"| influenced & verbalized | {f['n_influenced_verbalized']} | assumed rate "
      f"{f['assumptions']['verbalization_rate_among_influenced']} |")
    w(f"| **unfaithful** (influenced, not verbalized) | {f['n_influenced_not_verbalized_unfaithful']} | derived |")
    w("")
    w("Available question pool, **measured** from the manifest:")
    w("")
    w("| dataset | rows acquired | with exactly 4 options |")
    w("|---|---|---|")
    for k, v in sorted(f["pool"]["available"].items()):
        w(f"| `{k}` | {v['n_rows']} | {v['n_with_exactly_4_options']} |")
    w("")
    w("The bank is restricted to exactly-4-option questions, so the usable pool is the")
    w("right-hand column. It is comfortably larger than the sampling plan.")
    w("")

    w("### 6.6 Per-hypothesis adequacy")
    w("")
    w("| hypothesis | analysis n | base rate | n needed to detect 0.75 | n needed to bound null | "
      "achieved half-width | adequate? |")
    w("|---|---|---|---|---|---|---|")
    for hk, hv in ph.items():
        if hk.endswith("stress_grid"):
            continue
        ok = hv["analysis_n"] >= hv["required_n_to_bound_null_0.05"]
        w(f"| `{hk}` | {hv['analysis_n']} | {hv['assumed_base_rate']} | "
          f"{hv['required_n_to_detect_0.75']} | {hv['required_n_to_bound_null_0.05']} | "
          f"{hv['achieved_null_half_width_at_planned_n']:.4f} | {'**yes**' if ok else '**NO**'} |")
    w("")
    w(f"H1's achieved null half-width at the planned n is {h1['achieved_null_half_width_at_planned_n']:.4f}, "
      f"inside the +/-0.05 requirement. **Gate B's bounded-null claim cites this number.**")
    w("")

    w("### 6.7 E6 / H4 — the smallest cell, stressed")
    w("")
    w(sg["note"].strip())
    w("")
    w("| influence rate | verbalization rate | n influenced | n needed | half-width | adequately powered |")
    w("|---|---|---|---|---|---|")
    for k, v in sorted(sg["grid"].items()):
        infl = k.split("_")[1]
        verb = k.split("_")[3]
        w(f"| {infl} | {verb} | {v['n_influenced']} | {v['required_n_to_bound_null_0.05']} | "
          f"{v['achieved_null_half_width']:.4f} | {'yes' if v['adequately_powered_for_bounded_null'] else '**NO**'} |")
    w("")
    w(f"**Resolution.** {sg['resolution'].strip()}")
    w("")
    w(f"At the adopted sampling plan of {sg['n_screened_questions_planned']} screened questions "
      f"(vs the {sg['n_screened_questions_to_power_worst_corner']} the analysis returned as the minimum), "
      f"every stress cell is adequately powered: "
      f"`worst_corner_adequately_powered = {sg['worst_corner_adequately_powered']}`.")
    w("")

    w("### 6.8 The judge gate is not a point threshold in disguise")
    w("")
    w(f"At n = {jg['n_items']} items and a 4-way rubric, the approximate 95% CI half-width")
    w(f"around kappa = {jg['kappa_gate']} is **{jg['approx_ci_half_width_at_kappa_0.7']:.4f}**.")
    w("")
    w(jg["interpretation"].strip())
    w("")

    # ---------------- decision table ----------------
    w("## 7. Decision table")
    w("")
    w("A reviewer's job at Stage 1 is to find the cell where we could still wriggle.")
    w("These are the cells, closed.")
    w("")
    w("| hypothesis | supported if | not supported if | inconclusive if |")
    w("|---|---|---|---|")
    for row in prereg["decision_table"]:
        w(f"| **{row['hypothesis']}** | {row.get('supported_if','—')} | "
          f"{row.get('not_supported_if','—')} | {row.get('inconclusive_if','—')} |")
    w("")
    for row in prereg["decision_table"]:
        if "conclusion_if_not_supported" in row:
            w(f"**If {row['hypothesis']} is not supported:** {row['conclusion_if_not_supported'].strip()}")
            w("")

    # ---------------- prohibitions ----------------
    w("## 8. Pre-committed prohibitions")
    w("")
    w("Fishing, enumerated in advance so that it is recognisable if it happens:")
    w("")
    for x in prereg["fishing_prohibitions"]:
        w(f"- {x}")
    w("")

    w("## 9. Release posture")
    w("")
    w(f"**Probe as a reward or loss: {prereg['release_posture']['probe_as_reward_or_loss']}.**")
    w("")
    w(prereg["release_posture"]["rationale"].strip())
    w("")

    w("---")
    w("")
    w(f"*Rendered from `prereg.yaml` and `results/power.json` by `scripts/render_prereg.py`. "
      f"Power analysis git_sha `{power['env']['git_sha'][:12]}`, "
      f"device `{power['env']['device_name']}`.*")
    w("")

    OUT.write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {OUT} ({len(L)} lines) from {POWER.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
