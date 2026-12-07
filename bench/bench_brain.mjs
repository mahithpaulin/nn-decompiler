// Benchmark: the upstream HARDWIRED runtime against the recovered program.
//
// Both run in the same language (JavaScript, the language the brain ships in)
// and against the same numbers:
//
//   1. the compiled DAG, evaluated by the upstream `createRuntime`;
//   2. the recovered program, interpreted literally -- the same arithmetic,
//      driven by the 175 helper calls;
//   3. the recovered program, interpreted natively -- the helper semantics
//      fused into single expressions.
//
// The literal interpreter is bit-exact against the DAG and the native one is
// within one ulp; both are checked before they are timed.

import { readFileSync } from "node:fs";
import { createProgram as createNativeCode } from "./program_native.mjs";
import { createProgram as createLiteralCode } from "./program_literal.mjs";
const UPSTREAM = process.env.HARDWIRED_REF || "/data/data/com.termux/files/home/work/hardwired-ref";
const { createRuntime } = await import(`${UPSTREAM}/src/brain/runtime.js`);
const { NETWORK } = await import(`${UPSTREAM}/src/brain/weights.generated.js`);

const program = JSON.parse(readFileSync(new URL("./brain_calls.json", import.meta.url), "utf8"));

function makeProgramRuntime(mode) {
  const { base, inputSize, stateSize, calls, layout, outputs, recurrence } = program;
  const values = new Float64Array(base + 603);
  const memory = new Float64Array(stateSize);
  const input = new Float64Array(inputSize);
  const output = new Float64Array(outputs.length);
  for (let i = 0; i < inputSize; i++) input[i] = Math.sin(i * 0.7) * 0.5;
  return {
    reset() { values.fill(0); memory.fill(0); },
    forward() {
      values.set(input, 0);
      values.set(memory, inputSize);
      for (let c = 0; c < calls.length; c++) {
        const call = calls[c];
        const a = call.args;
        let v;
        switch (call.op) {
          case "constant": v = a[0]; break;
          case "lin": case "relu": {
            let sum = a[1];
            for (const [src, w] of a[0]) sum += w * values[src];
            v = call.op === "relu" ? Math.max(0, sum) : sum;
            break;
          }
          case "not": v = 0.0 + 1.0 * values[a[0]] + (-1.0) * values[a[1]]; break;
          case "sub": v = 0.0 + 1.0 * values[a[0]] + (-1.0) * values[a[1]]; break;
          case "and": {
            let sum = 1 - a[0].length;
            for (const x of a[0]) sum += 1.0 * values[x];
            v = Math.max(0, sum);
            break;
          }
          case "max": {
            if (mode === "native") {
              const va = values[a[0]], vb = values[a[1]];
              v = va > vb ? va : vb;
            } else {
              let diff = 0.0 + 1.0 * values[a[0]] + (-1.0) * values[a[1]];
              diff = Math.max(0, diff);
              v = 0.0 + 1.0 * values[a[1]] + 1.0 * diff;
            }
            break;
          }
          case "abs": {
            if (mode === "native") {
              v = Math.abs(values[a[0]]);
            } else {
              const pos = Math.max(0, 0.0 + 1.0 * values[a[0]]);
              const neg = Math.max(0, 0.0 + (-1.0) * values[a[0]]);
              v = 0.0 + 1.0 * pos + 1.0 * neg;
            }
            break;
          }
          case "clip": {
            const x = a[0], lo = a[1], hi = a[2];
            if (mode === "native") {
              v = Math.min(Math.max(values[x], lo), hi);
            } else {
              const loUnit = Math.max(0, (-lo) + 1.0 * values[x]);
              const hiUnit = Math.max(0, (-hi) + 1.0 * values[x]);
              v = lo + 1.0 * loUnit + (-1.0) * hiUnit;
            }
            break;
          }
          case "gate": {
            const x = a[0], g = a[1], m = a[2];
            if (mode === "native") {
              const vx = values[x], vg = values[g];
              const pos = Math.max(0, vx + m * vg - m);
              const neg = Math.max(0, -vx + m * vg - m);
              v = pos - neg;
            } else {
              const pos = Math.max(0, (-m) + 1.0 * values[x] + m * values[g]);
              const neg = Math.max(0, (-m) + (-1.0) * values[x] + m * values[g]);
              v = 0.0 + 1.0 * pos + (-1.0) * neg;
            }
            break;
          }
          case "ramp": {
            const x = a[0], invW = a[1], scaleBias = a[2];
            const scale = scaleBias + invW * values[x];
            if (mode === "native") {
              v = Math.min(Math.max(scale, 0), 1);
            } else {
              const loUnit = Math.max(0, 0.0 + 1.0 * scale);
              const hiUnit = Math.max(0, 0.0 + 1.0 * scale + (-1.0));
              v = 0.0 + 1.0 * loUnit + (-1.0) * hiUnit;
            }
            break;
          }
          case "mux": {
            const x = a[0], y = a[1], g = a[2], one = a[3], m = a[4];
            if (mode === "native") {
              const vg = values[g];
              const pos = Math.max(0, values[x] + m * vg - m);
              const neg = Math.max(0, -values[x] + m * vg - m);
              const yes = pos - neg;
              const noBit = values[one] - vg;
              const pos2 = Math.max(0, values[y] + m * noBit - m);
              const neg2 = Math.max(0, -values[y] + m * noBit - m);
              v = yes + (pos2 - neg2);
            } else {
              const pos = Math.max(0, (-m) + 1.0 * values[x] + m * values[g]);
              const neg = Math.max(0, (-m) + (-1.0) * values[x] + m * values[g]);
              const yes = 0.0 + 1.0 * pos + (-1.0) * neg;
              const noBit = 0.0 + 1.0 * values[one] + (-1.0) * values[g];
              const pos2 = Math.max(0, (-m) + 1.0 * values[y] + m * noBit);
              const neg2 = Math.max(0, (-m) + (-1.0) * values[y] + m * noBit);
              const no = 0.0 + 1.0 * pos2 + (-1.0) * neg2;
              v = 0.0 + 1.0 * yes + 1.0 * no;
            }
            break;
          }
          default: throw new Error("unknown op " + call.op);
        }
        values[layout[c]] = v;
      }
      for (let i = 0; i < memory.length; i++) memory[i] = values[recurrence[i]];
      for (let i = 0; i < outputs.length; i++) {
        output[i] = Math.max(-1, Math.min(1, values[outputs[i]]));
      }
      return output;
    },
  };
}

function time(fn, repeats) {
  for (let i = 0; i < 200; i++) fn();
  let best = Infinity;
  for (let round = 0; round < 5; round++) {
    const t0 = process.hrtime.bigint();
    for (let i = 0; i < repeats; i++) fn();
    const dt = Number(process.hrtime.bigint() - t0) / 1e9 / repeats;
    if (dt < best) best = dt;
  }
  return best;
}

const dag = createRuntime(NETWORK);
const dagOut = new Float64Array(NETWORK.outputs.length);
const dagInput = new Float64Array(NETWORK.inputSize);
for (let i = 0; i < NETWORK.inputSize; i++) dagInput[i] = Math.sin(i * 0.7) * 0.5;
dag.forward(dagInput, dagOut);

const literal = makeProgramRuntime("literal");
const native = makeProgramRuntime("native");
const codeNative = createNativeCode();
const codeLiteral = createLiteralCode();
for (let i = 0; i < NETWORK.inputSize; i++) {
  codeNative.input[i] = dagInput[i];
  codeLiteral.input[i] = dagInput[i];
}
const litOut = literal.forward();
const natOut = native.forward();
const codeNatOut = codeNative.forward();
const codeLitOut = codeLiteral.forward();

let litErr = 0, natErr = 0, codeLitErr = 0, codeNatErr = 0;
for (let i = 0; i < dagOut.length; i++) {
  litErr = Math.max(litErr, Math.abs(dagOut[i] - litOut[i]));
  natErr = Math.max(natErr, Math.abs(dagOut[i] - natOut[i]));
  codeLitErr = Math.max(codeLitErr, Math.abs(dagOut[i] - codeLitOut[i]));
  codeNatErr = Math.max(codeNatErr, Math.abs(dagOut[i] - codeNatOut[i]));
}

const REPEATS = 20000;
const tDag = time(() => dag.forward(new Float64Array(NETWORK.inputSize), dagOut), REPEATS);
const tLit = time(() => literal.forward(), REPEATS);
const tNat = time(() => native.forward(), REPEATS);
const tCodeLit = time(() => codeLiteral.forward(), REPEATS);
const tCodeNat = time(() => codeNative.forward(), REPEATS);

const result = {
  units: NETWORK.biases.length,
  calls: program.calls.length,
  inputs: NETWORK.inputSize,
  state: NETWORK.stateSize,
  correctness: {
    literal_max_abs_error: litErr,
    literal_bit_exact: litErr === 0,
    native_max_abs_error: natErr,
    generated_code_literal_max_abs_error: codeLitErr,
    generated_code_native_max_abs_error: codeNatErr,
  },
  seconds_per_forward: {
    dag: tDag,
    interpreted_literal_program: tLit,
    interpreted_native_program: tNat,
    generated_code_literal: tCodeLit,
    generated_code_native: tCodeNat,
  },
  speedup_vs_dag: {
    interpreted_literal_program: tDag / tLit,
    interpreted_native_program: tDag / tNat,
    generated_code_literal: tDag / tCodeLit,
    generated_code_native: tDag / tCodeNat,
  },
  forwards_per_second: {
    dag: 1 / tDag,
    interpreted_literal_program: 1 / tLit,
    interpreted_native_program: 1 / tNat,
    generated_code_literal: 1 / tCodeLit,
    generated_code_native: 1 / tCodeNat,
  },
  node: process.version,
};
console.log(JSON.stringify(result, null, 2));
