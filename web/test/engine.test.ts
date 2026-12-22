import assert from "node:assert/strict";
import { after, before, beforeEach, describe, it } from "node:test";
import { Engine } from "../src/engine.js";
import type { Model } from "../src/runtime.js";
import { tokenize } from "../src/text.js";
import { fixtures, nodeEngine, thresholds } from "./helpers.js";

const TYPED = "ذهبت الى المدرسه في الرياظ مع صديقي ثم رجعنا الى البيت";
const words = (text: string) => tokenize(text).tokens.map((token) => token.value);

describe("how often the model runs", () => {
  let model: Model;
  let newEngine: () => Engine;
  let runs = 0;
  before(async () => {
    const loaded = await nodeEngine();
    model = loaded.model;
    const { lexicon, leftWindow, rightWindow } = loaded.bundle;
    newEngine = () =>
      new Engine(
        lexicon,
        (inputs) => {
          runs++;
          return model.score(inputs);
        },
        { leftWindow, rightWindow, visibleRight: fixtures.source.visible_right, thresholds },
      );
  });
  beforeEach(() => {
    runs = 0;
  });
  after(() => model.release());

  it("scores each word once, however many it changes", async () => {
    const engine = newEngine();
    const tokens = words(TYPED);
    assert.ok((await engine.fix(tokens)).length > 1);
    assert.equal(runs, engine.judgedPositions(tokens).length);
  });

  it("scores nothing again when the text hasn't changed", async () => {
    const engine = newEngine();
    const first = await engine.fix(words(TYPED));
    runs = 0;
    assert.deepEqual(await engine.fix(words(TYPED)), first);
    assert.equal(runs, 0);
  });

  it("scores only the new word and the words that read it when text is added", async () => {
    const engine = newEngine();
    await engine.fix(words(TYPED));
    runs = 0;
    await engine.fix(words(`${TYPED} مساء`));
    assert.equal(runs, 1 + fixtures.source.visible_right);
  });

  it("finds the same changes while a text is typed word by word as in a fresh engine", async () => {
    const engine = newEngine();
    for (const { tokens } of fixtures.sentences.slice(0, 2)) {
      for (let length = 1; length <= tokens.length; length++) {
        const typed = tokens.slice(0, length);
        assert.deepEqual(await engine.fix(typed), await newEngine().fix(typed));
      }
    }
  });
});
