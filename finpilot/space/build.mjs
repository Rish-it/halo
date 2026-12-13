// Build from archived evidence, never from live models or API calls.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";

assert(process.argv.length === 2 || (process.argv.length === 3 && process.argv[2] === "--check"),
  "Usage: node build.mjs [--check]");
const files = [];
function evidence(name) {
  return JSON.parse(readFileSync(new URL(`evidence/${name}.json`, import.meta.url), "utf8"));
}

function excerpt(name, label, purpose) {
  const data = evidence(name);
  files.push({ label, purpose, sha: data.source_sha256 });
  return data;
}

const scores = excerpt("aggregate", "competition/results/v7-evaluation.json",
  "N22 aggregate · india_batch_16, fresh.rows[all pooled], bfcl.summary.bfcl");
const run = excerpt("departments", "jobs/N10-v7-dept-eval/results/departments-v7.json",
  "Calls, replies and verdicts by item ID · summary.by_kind.ask");
assert.equal(run.source_sha256, scores.departments.source_sha256);
assert.equal(run.items.length, 3);
const promptData = readFileSync(new URL("../candidates/all_departments.jsonl", import.meta.url), "utf8");
const promptSha = createHash("sha256").update(promptData).digest("hex");
files.push({ label: "finpilot/candidates/all_departments.jsonl",
  purpose: "User turns and missing fields by item ID", sha: promptSha });
assert.equal(promptSha, "95c49653a3bd5c69699d56067a23eae95da3c9da8feb5239d90490b62db85824",
  "Department prompts differ from the archived evaluation inputs");
const prompts = promptData.trim().split("\n").map(line => JSON.parse(line));
const { total, classes, invented, rejected } = excerpt("taxonomy", "ops/reports/v7-error-taxonomy.md",
  "Unified cross-lane taxonomy · department clarification review");
const { model, adapter, dataset } = excerpt("identifiers", "ops/drafts/v7-model-card.md",
  "Model, adapter and dataset identifiers");
const indiaDigests = evidence("india");
for (const arm of ["base", "v7"]) {
  files.push({ label: `jobs/N16-india-timing/results/${arm}.jsonl`,
    purpose: `N16 India · batch 16 · ${arm} per-item results`, sha: indiaDigests[arm] });
}
for (const file of files) assert.match(file.sha, /^[a-f0-9]{64}$/);

const version = run.settings.checkpoint;
assert.equal(version, "v7");
assert(run.complete && run.summary.items_with_error === 0);
assert.equal(scores.fresh.status, "ok");
const india = scores.india_batch_16;
const fresh = scores.fresh.rows["all pooled"];
const bfcl = scores.bfcl.summary.bfcl;
assert.equal(fresh.base_passed + fresh.fixed - fresh.broken, fresh.candidate_passed);
const ask = run.summary.by_kind.ask;
assert.deepEqual(ask, scores.departments.summary.by_kind.ask);
const misses = ask.items - ask.correct;
assert.equal(invented + rejected, misses);
assert.equal(classes.reduce((sum, entry) => sum + entry.count, 0), total);
const peak = Math.max(...classes.map(entry => entry.count));

function escape(text) {
  return String(text).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
}

function replay(id, title, note, missing) {
  const item = run.items.find(row => row.id === id);
  const turns = prompts.find(row => row.id === id).turns;
  assert.equal(item.log.length, turns.length);
  assert.equal(item.calls.length, turns.length);
  if (!missing) assert(new Set(item.calls.map(call => call.name)).size > 1);
  const steps = turns.map((turn, i) => {
    const call = item.calls[i];
    const log = item.log[i];
    assert.equal(call.turn, i);
    assert.equal(log.turn, i);
    assert.equal(log.correct, !missing);
    assert.equal(log.expected_action, turn.expected_action);
    if (missing) {
      assert.equal(turn.missing_field, missing);
      assert(Object.hasOwn(call.args, missing));
      assert(!turn.user.includes(String(call.args[missing])));
    } else {
      assert(log.verified_tool_output && log.used_expected_tool);
      assert.equal(call.name, turn.tool);
      assert.deepEqual(call.args, turn.args);
    }
    const args = Object.entries(call.args).map(([key, value]) => {
      const arg = escape(key + "=" + JSON.stringify(value));
      return key === missing ? `<mark>${arg}</mark>` : arg;
    });
    return `<section><h4>${i ? "Follow-up" : "User"}</h4><p>${escape(turn.user)}</p>
      <h4>Recorded call</h4><pre>${escape(call.name)}(\n  ${args.join(",\n  ")}\n)</pre>
      <h4>Model reply · verbatim</h4><blockquote>${escape(log.answer)}</blockquote></section>`;
  });
  return `<details name="cases" ${missing ? "" : "open"}>
    <summary><span class="${missing ? "fail" : "pass"}">${missing ? "Miss" : "Pass"}</span>${title}</summary>
    <div class="body"><p class="note">${note}</p>${steps.join("")}
    <small>Recorded item · ${id}</small></div></details>`;
}

const cases = [
  replay("dept-accounting-0", "Apple’s gross margin",
    "The follow-up refers to the same cost and revenue. The model switches calculators and reuses both inputs. The evaluator verified both outputs."),
  replay("dept-personal_tax-36", "HRA · why Mumbai?",
    "The user omitted the city. The model supplied Mumbai. Ask where the rented home is before calculating the housing allowance exemption.", "city"),
  replay("dept-personal_tax-37", "How long were the shares held?",
    "The user supplied purchase and sale prices. The model invented a holding period. Ask how many months the user held the shares before calculating tax.", "holding_months"),
];

assert([adapter, dataset].every(name => name.includes(version)));
const fraction = (n, size) => n.toLocaleString("en-US") + "/" + size.toLocaleString("en-US");

const html = `<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FinPilot ${version} · Finance tool replays</title>
<style>${readFileSync(new URL("style.css", import.meta.url), "utf8")}</style>
<main>
<header><strong>FinPilot / ${version}</strong><a href="#sources">Evidence ↓</a></header>
<p class="kicker">Halo · ${escape(model)} · Saved evaluations</p>
<h1>When should a calculator ask a question?</h1>
<p class="lead">In the N16 batch-16 run, FinPilot passed ${fraction(india.v7_correct, india.items_per_arm)} frozen India items. When a question lacked a required input, it passed only <b>${fraction(ask.correct, ask.items)}</b> clarification checks. Inspect the arguments before trusting the answer.</p>
<table>
<caption>Items passed · paired within each run where a base is shown</caption>
<thead><tr><th>Evaluation</th><th>Base</th><th>FinPilot ${version}</th></tr></thead>
<tbody>
<tr><th>India · frozen · N16 · batch 16</th><td>${fraction(india.base_correct, india.items_per_arm)}</td><td>${fraction(india.v7_correct, india.items_per_arm)}</td></tr>
<tr><th>Fresh · seed ${scores.fresh.seed}</th><td>${fraction(fresh.base_passed, fresh.n)}</td><td>${fraction(fresh.candidate_passed, fresh.n)}</td></tr>
<tr><th>BFCL · raw count</th><td>—</td><td>${fraction(bfcl.passed, bfcl.n)}</td></tr>
</tbody></table>
<p class="fine">India uses the paired N16 run (${escape(india.source)}). Fresh pools India, BFCL, FinQA, TAT-QA and ConvFinQA. The separate BFCL run has no paired base here. India checks answers. Department replays also test tool use. <a href="#sources">Source files</a></p>
<h2>Replay the decisions</h2>
<p>Open a case to inspect the saved turns. Highlighted arguments came from the model. These examples are for evaluation only.</p>
${cases.join("\n")}
<p>Of the ${misses} failed clarification checks, the model called tools with invented inputs in ${invented} cases. In the remaining ${rejected}, the audit found valid requests for information that the keyword scorer rejected.</p>
<h2>What went wrong?</h2>
<p>The <a href="#sources">error audit</a> classified ${total} misses across BFCL, calculator-assisted FinQA, TAT-QA and ConvFinQA, and department tasks. Each bar counts items. Some failures reflect scoring rules or reference errors.</p>
<figure>
${classes.map(({label, count}) => `<div class="bar"><span>${escape(label)}</span><i style="--width:${count / peak * 100}%"></i><b>${count}</b></div>`).join("\n")}
</figure>
<aside><h2>Who reuses what?</h2>
<p>These identifiers are drafts. Confirm public access to both repositories before reuse.</p>
<dl>
<dt>Adapter · application developers</dt><dd>Load <code>${escape(adapter)}</code> on ${escape(model)} with the matching chat template. Confirm required inputs before executing a call.</dd>
<dt>Dataset · trainers</dt><dd>Use <code>${escape(dataset)}</code> with <code>finpilot/build_v7.py --rebuild</code> to reconstruct the training mix locally.</dd>
<dt>Evaluation · model teams</dt><dd>Run <code>finpilot/eval_agent.py</code> on the same cases for both models. Keep the decoding settings fixed.</dd>
<dt>Scorer · tool builders</dt><dd>Reuse the department checks in <code>finpilot/eval_agent.py</code> with the calculator registry in <code>finpilot/fintools.py</code>. Review rejected clarification wording separately. For report arithmetic, use <code>calculate</code> from <code>finpilot/fincalc.py</code>.</dd>
</dl></aside>
<footer id="sources"><h2>Evidence</h2>
<p>The offline build uses excerpts in <code>finpilot/space/evidence/</code> and the checked-in prompts. SHA-256 digests below identify the full source files. Some archives require project access.</p>
${files.map(({label, purpose, sha}) => `<p><strong>${purpose}</strong><br><code>${label}<br>${sha}</code></p>`).join("\n")}
</footer></main></html>
`;
const output = new URL("index.html", import.meta.url);
if (process.argv.includes("--check")) {
  assert(readFileSync(output, "utf8") === html, "Static page differs from archived inputs");
} else {
  writeFileSync(output, html);
}

