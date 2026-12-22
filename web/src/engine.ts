/** Scores each word against its neighbors, as tinyfix_ar/engine.py does, and fixes text the way the typing app does. */

import type { Lexicon } from "./lexicon.js";
import { PAD, START } from "./text.js";

/** The token ids the model reads to judge one word. */
export interface ModelInputs {
  left: BigInt64Array;
  right: BigInt64Array;
  candidates: BigInt64Array;
  kinds: BigInt64Array;
}

/**
 * Runs the model on one word: a score for each candidate. Words are never scored together, because the int8 model
 * quantizes its activations per batch, which would make a word's scores depend on the words beside it.
 */
export type Scorer = (inputs: ModelInputs) => Promise<Float32Array>;

/** How far the best candidate must beat the typed word before it is swapped in, as in tinyfix_ar.engine.Thresholds. */
export interface Thresholds {
  /** For a known misspelling (ان, الى), which is wrong whatever replaces it. */
  misspelled: number;
  /** For a valid word, by the kind of swap ("hamza", "typo", …), with a default for kinds not listed. */
  valid: Readonly<Record<string, number>> & { readonly default: number };
}

export interface EngineSettings {
  leftWindow: number;
  rightWindow: number;
  /** How many words after a word the model reads. The app sees only what has been typed so far. */
  visibleRight: number;
  thresholds: Thresholds;
}

export interface Judgement {
  /** Index of the word in the token list. */
  position: number;
  typed: string;
  /** The candidate the model likes best, other than the typed word. */
  best: string;
  /** How much better best scores than the typed word. */
  margin: number;
  /** The kind of edit that links best to the typed word. */
  kind: string;
  /** The typed word is a known misspelling. */
  misspelled: boolean;
}

/** The value numpy uses for a padded candidate, so it never wins. */
const PADDED_SCORE = -1e4;

export class Engine {
  /** The scores of the last text, by what the model read for each word, so typing on only scores what changed. */
  private lastScores: ReadonlyMap<string, Float32Array> = new Map();

  constructor(
    private readonly lexicon: Lexicon,
    private readonly score: Scorer,
    private readonly settings: EngineSettings,
  ) {}

  /** The words before a word, oldest first after START, and the visible words after it, nearest last. */
  context(tokenIds: readonly number[], position: number): { left: number[]; right: number[] } {
    const { leftWindow, rightWindow, visibleRight } = this.settings;
    const left = [START, ...tokenIds].slice(Math.max(0, position + 1 - leftWindow), position + 1);
    const right = tokenIds.slice(position + 1, position + 1 + Math.min(visibleRight, rightWindow)).reverse();
    return {
      left: [...Array<number>(leftWindow - left.length).fill(PAD), ...left],
      right: [...Array<number>(rightWindow - right.length).fill(PAD), ...right],
    };
  }

  /** The words the model judges: Arabic words in the vocabulary that have neighbors. */
  judgedPositions(tokens: readonly string[]): number[] {
    return tokens.flatMap((token, position) => (this.lexicon.isJudged(token) ? [position] : []));
  }

  /** Model inputs for the word at a position, reading the words around it as they are in tokenIds. */
  inputs(tokenIds: readonly number[], position: number): ModelInputs {
    const { left, right } = this.context(tokenIds, position);
    const { ids, kinds } = this.lexicon.candidates(tokenIds[position]!);
    return {
      left: BigInt64Array.from(left, BigInt),
      right: BigInt64Array.from(right, BigInt),
      candidates: BigInt64Array.from(ids, BigInt),
      kinds: BigInt64Array.from(kinds, BigInt),
    };
  }

  /** Judges every word with the words around it as they are in tokens, like Fixer.judge. */
  judge(tokens: readonly string[]): Promise<Judgement[]> {
    return this.read(tokens, false);
  }

  /**
   * The judgements that change the text, made left to right: each word is judged after the words before it have been
   * fixed, and against the words after it as typed. A later change can't affect a word judged that way, so each word is
   * judged once.
   */
  async fix(tokens: readonly string[]): Promise<Judgement[]> {
    return (await this.read(tokens, true)).filter((judgement) => this.changes(judgement));
  }

  /** Whether the thresholds swap the best candidate in. */
  changes(judgement: Judgement): boolean {
    const { valid, misspelled } = this.settings.thresholds;
    return judgement.margin >= (judgement.misspelled ? misspelled : (valid[judgement.kind] ?? valid.default));
  }

  /** Judges the words left to right, each reading the words before it as typed or, when fixing, as fixed. */
  private async read(tokens: readonly string[], fixing: boolean): Promise<Judgement[]> {
    const tokenIds = tokens.map((token) => this.lexicon.tokenId(token));
    const scores = new Map<string, Float32Array>();
    const judgements: Judgement[] = [];
    for (const position of this.judgedPositions(tokens)) {
      const inputs = this.inputs(tokenIds, position);
      const key = `${inputs.left},${inputs.right},${inputs.candidates[0]}`;
      const wordScores = this.lastScores.get(key) ?? (await this.score(inputs));
      scores.set(key, wordScores);
      const judgement = this.pick(tokens[position]!, position, wordScores);
      judgements.push(judgement);
      if (fixing && this.changes(judgement)) tokenIds[position] = this.lexicon.tokenId(judgement.best);
    }
    this.lastScores = scores;
    return judgements;
  }

  private pick(typed: string, position: number, scores: Float32Array): Judgement {
    const typedId = this.lexicon.tokenId(typed);
    const { ids, kinds } = this.lexicon.candidates(typedId);
    if (scores.length !== ids.length) {
      throw new Error(`The model returned ${scores.length} scores for ${ids.length} candidates.`);
    }
    const scoreAt = (column: number) => (ids[column] === PAD ? PADDED_SCORE : scores[column]!);
    let best = 1;
    for (let column = 2; column < ids.length; column++) if (scoreAt(column) > scoreAt(best)) best = column;
    return {
      position,
      typed,
      best: this.lexicon.words[ids[best]!]!,
      margin: Math.fround(scoreAt(best) - scoreAt(0)),
      kind: this.lexicon.kindName(kinds[best]!),
      misspelled: !this.lexicon.isValid(typedId),
    };
  }
}
