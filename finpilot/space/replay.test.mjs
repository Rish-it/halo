import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import test from "node:test";

const html = readFileSync(new URL("index.html", import.meta.url), "utf8");
const browser = process.env.CHROME;

test("The checked-in evidence reproduces the page without archive paths", () => {
  execFileSync(process.execPath, [fileURLToPath(new URL("build.mjs", import.meta.url)), "--check"]);
  const run = JSON.parse(readFileSync(new URL("evidence/departments.json", import.meta.url), "utf8"));
  assert.equal(run.items.length, 3);
  for (const item of run.items) {
    assert(html.includes(`Recorded item · ${item.id}`));
    for (const turn of item.log) {
      const reply = turn.answer.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
      assert(html.includes(`<blockquote>${reply}</blockquote>`));
    }
  }
});

test("The page is standalone and includes a verified chain and both missing inputs", () => {
  assert.doesNotMatch(html, /<script|\bsrc=|href="(?!#)|@import|url\(/i);
  const panels = [...html.matchAll(/<details[^>]*>([\s\S]+?)<\/details>/g)].map(match => match[1]);
  assert.equal(panels.length, 3);
  assert.match(panels[0], /gross_margin\([\s\S]+ratio\(/);
  assert.match(panels[1], /<mark>city="Mumbai"<\/mark>/);
  assert.match(panels[2], /<mark>holding_months=\d+<\/mark>/);
  for (const panel of panels) {
    assert.match(panel, /<summary>.+<\/summary>/);
    assert.match(panel, /Recorded item · dept-/);
    assert.equal(panel.match(/<pre>/g).length, panel.match(/<blockquote>/g).length);
  }
});

test("Failure classes reconcile and only paired runs have a baseline", () => {
  const counts = [...html.matchAll(/class="bar".*?<b>(\d+)<\/b>/g)];
  assert.equal(counts.length, 10);
  assert.equal(counts.reduce((sum, match) => sum + Number(match[1]), 0),
    Number(html.match(/classified (\d+) misses/)[1]));
  assert.match(html, /BFCL · raw count<\/th><td>—<\/td>/);
  assert.equal(html.match(/<td>\d+\/\d+<\/td><td>\d+\/\d+<\/td>/g).length, 2);
  assert.equal(html.match(/<br>[a-f0-9]{64}<\/code>/g).length, 7);
  assert.match(html, /N16 · batch 16<\/th><td>166\/200<\/td><td>200\/200<\/td>/);
  assert.match(html, /paired N16 run .*ap-YO55XiwdNLPhFscfn05DX6/);
  assert.match(html, /base\.jsonl<br>28150426b398bc1536923540d2282af6fd4288f00b9bdcfa2569b236526fdf04/);
  assert.match(html, /v7\.jsonl<br>21ea9ddfd4ac91219f8f3a7445e0f8c56a209a4cc9c204304d48edc40b505fed/);
});

// Inject checks only into the temporary copy opened by the browser.
const checks = `<script>
const cases = [...document.querySelectorAll("details")];
const valid = cases.map(panel => {
  if (!panel.open) panel.querySelector("summary").click();
  const replies = [...panel.querySelectorAll("blockquote")];
  return panel.open && replies.length && replies.every(reply =>
    reply.offsetHeight && reply.textContent.trim()) &&
    document.documentElement.scrollWidth <= innerWidth;
});
if (valid.length === 3 && valid.every(Boolean) &&
    document.querySelectorAll("mark").length === 2 &&
    document.querySelectorAll(".bar").length === 10 &&
    performance.getEntriesByType("resource").length === 0) {
  document.body.dataset.result = "passed";
}
</script>`;

for (const width of [375, 1280]) {
  test(`Saved replies open without network requests or overflow at ${width}px`, { skip: !browser }, () => {
    const dir = mkdtempSync(join(tmpdir(), "finpilot-space-"));
    try {
      const path = join(dir, "index.html");
      writeFileSync(path, html.replace("</main>", "</main>" + checks));
      const dom = execFileSync(browser, [
        "--headless", "--disable-background-networking", "--disable-gpu",
        `--user-data-dir=${dir}`, `--window-size=${width},900`, "--dump-dom", pathToFileURL(path).href,
      ], { encoding: "utf8", timeout: 20000 });
      assert(dom.includes('<body data-result="passed">'), "Browser replay checks failed");
    } finally {
      rmSync(dir, { recursive: true, force: true, maxRetries: 3 });
    }
  });
}
