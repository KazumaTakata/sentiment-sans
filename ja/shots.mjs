// Pictures of the Japanese demo in WebKit, for the browsers that can't show it: demo/ja/*.png. Needs playwright.
//     node ja/shots.mjs [address of the demo]
import { mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { webkit } from "playwright";

const page = process.argv[2] ?? "http://127.0.0.1:8765/demo/ja.html";
const out = fileURLToPath(new URL("../demo/ja/", import.meta.url));
mkdirSync(out, { recursive: true });
const browser = await webkit.launch();
await Promise.all(
  ["light", "dark"].map(async (colorScheme) => {
    const tab = await browser.newPage({ viewport: { width: 1280, height: 1000 }, deviceScaleFactor: 2, colorScheme });
    await tab.goto(page);
    await tab.evaluate(() => document.fonts.ready);
    for (const part of await tab.locator("[data-shot]").all())
      await part.screenshot({ path: `${out}${await part.getAttribute("data-shot")}-${colorScheme}.png` });
    // The sample texts, as plain text of the same width as the text field.
    await tab.evaluate(() => {
      const editor = document.querySelector("textarea");
      const copy = document.createElement("p");
      copy.id = "copy";
      copy.className = "sentiment";
      copy.style.cssText = `white-space: pre-wrap; margin: 0; width: ${editor.clientWidth}px; font-size: 20px; line-height: 1.6`;
      editor.after(copy);
    });
    for (const name of await tab.locator('input[name="sample"]').evaluateAll((all) => all.map((radio) => radio.value)))
      for (const engine of ["lexicon", "neural", "plain"]) {
        await tab.evaluate(
          ([name, engine]) => {
            document.getElementById(`e-${engine}`).checked = true;
            document.getElementById("copy").textContent = SAMPLES[name];
          },
          [name, engine],
        );
        await tab.locator("#copy").screenshot({ path: `${out}${name}-${engine}-${colorScheme}.png` });
      }
  }),
);
await browser.close();
