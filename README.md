# model-exper

Edit a running language model's context and KV cache between any two tokens, steer its activations, and look inside it, in Rust on [candle](https://github.com/huggingface/candle).

The decoder is written here rather than taken from candle-transformers because those models hide their KV cache inside each attention layer. Here the cache is a value you own. You can delete slots from it, insert or replace them, hide them from attention, move them to other positions, snapshot it, or rewrite its tensors directly. Hooks see every intermediate activation along the way.

Supported architectures: **llama, mistral, qwen2, qwen3** (Llama 3 RoPE scaling and Qwen3 q/k-norm included). The default model is `Qwen/Qwen3-0.6B`, the one learn-mech-interp's steering experiments use.

## Quick start

```sh
cargo run --release --features metal          # Apple GPU; drop the feature for CPU, or use --features cuda
```

The first run downloads the model into the Hugging Face cache. Then:

```
» :sample temp=0
» :chat My name is Ada and my favourite animal is the otter. In one sentence, who am I and what animal do I like?
» :snap base
» :gen
I am Ada, and I like the otter.
» :restore base
» :rep! /otter/ penguin          # replace, and recompute everything after it
» :gen
I am Ada, and I like penguins.
» :restore base
» :hide /Ada/ exact              # mask the name from attention
» :gen
I am an otter and I like animals.
```

`:help` lists everything: `:text` / `:ctx` to see slot numbers, `:del`, `:ins`, `:shift`, `:evict`, `:lens` (logit lens), `:dir` / `:pairs` / `:steer` / `:ablate` / `:neuron` for steering, and `:every N CMD` / `:when TEXT CMD` to run any command automatically right after a token is generated. `-e LINE`, `--script FILE` and `--batch` run commands non-interactively.

## Web playground

```sh
cargo run --release --features metal -- --serve        # then open http://127.0.0.1:8077
```

`--serve [ADDR]` runs the same REPL behind a local web page (it binds to 127.0.0.1 because REPL commands can read and write files):

- **Console and demos.** Type any REPL line, or play `data/demos/*.repl` and the persona tour line by line; `#` lines show as narration. Output streams token by token, and Stop ends a `:gen`.
- **Context strip.** Every slot, colored by origin. After each edit, removed slots stay briefly as struck-through ghosts, new ones are outlined, and hidden or moved ones are highlighted; "Last edit" lists the ranges.
- **Steering.** Sliders for the Big Five and the seven emotions send `:steer NAME resid.11 ALPHA` (block 11 on Qwen3-0.6B, the same depth on other models), plus persona `go ROLE`, capping, "only while writing" and Qwen3 thinking. A readout shows where the latest reply sits on each direction (a clean re-read: the reply's mean minus the prompt's).
- **Persona space map.** 2D, 3D (three PCs, drag to rotate) or 2D + time (slot order as depth). Each token is a clean re-read with steering off. The orange trail is the model's own steered residual stream as it writes. Points can be colored by origin, position, the Assistant Axis or any direction, and arrows show where each direction points.
- **Model switching.** Pick a cached model or type a repo (uncached ones download after a confirmation). Each model keeps its own persona space and directions: `out/` for Qwen3-0.6B, `out/models/<repo>/` for others. The "build directions" demo makes them in seconds; `:persona build` takes minutes. The same works at the prompt with `:model REPO` and `:models`.
- **Telemetry.** Every event (each command, each token with its live persona coordinates and axis projection, and the state after each command) is appended to `out/telemetry/<unix time>.jsonl`.

## The two kinds of edit

Every edit takes a `Mode`:

- **`Splice`** edits the cache in place. Slots after the edit keep the keys and values they were computed with. Their keys are re-rotated to the new positions (RoPE rotations compose, so moving a key from `p` to `p + d` is one more rotation by `d`). They still carry traces of deleted text and have never seen inserted text. This is cheap, and it is what streaming and long-context tricks do.
- **`Exact`** recomputes every slot after the edit, so the cache equals a fresh run over the edited text. It costs one prefill of the tail.

The difference between the two is an experiment in its own right: how much does the rest of the context remember of what you took out? `Session::recompute_from(i)` turns a spliced edit into an exact one at any time.

Hidden slots (`hide`) stay in the cache but nothing attends to them. Unhide them and they are back. `delete` with `Reposition::KeepGaps` leaves a hole in the positions; `Compact` closes it.

## Hooks at every phase point

Activation sites follow TransformerLens and the PyTorch hooks in learn-mech-interp. Blocks are 0-based: `Resid(11)` is the output of `model.layers[11]`, which is HF `hidden_states[12]` ("layer 12" in learn-mech-interp).

| Site | Shape | PyTorch equivalent |
| --- | --- | --- |
| `Embed` | (1, t, hidden) | `embed_tokens` output, `hidden_states[0]` |
| `Q(l)`, `K(l)` | (1, heads, t, head_dim) | after q/k-norm and RoPE; `K` is exactly what is cached |
| `V(l)` | (1, kv_heads, t, head_dim) | `v_proj` output |
| `Pattern(l)` | (1, heads, t, past + t) | `output_attentions` |
| `Heads(l)` | (1, t, heads × head_dim) | `o_proj` forward-pre-hook (per-head output) |
| `AttnOut(l)` | (1, t, hidden) | `o_proj` output |
| `ResidMid(l)` | (1, t, hidden) | residual between attention and MLP |
| `Neurons(l)` | (1, t, intermediate) | `down_proj` forward-pre-hook: `silu(gate) * up` |
| `MlpOut(l)` | (1, t, hidden) | `down_proj` output |
| `Resid(l)` | (1, t, hidden) | block forward hook, `hidden_states[l + 1]` |
| `Final` | (1, t, hidden) | after the final norm, into `lm_head` |

A hook returns the tensor the model carries on with, so the same trait covers reading, adding, ablating and patching. The generation loop adds three more points:

- `Hook::logits` edits the next-token logits before sampling (`LogitBias` bans or boosts tokens).
- `Hook::token` can override the sampled token before it is fed back.
- The `generate` callback runs right after each token is fed and gets the whole `Session`, so it can edit the context, change steering, snapshot, or stop.

`HookCtx` tells a hook the site, the phase (`Feed`, `Generate`, `Recompute`, `Probe`) and each row's slot: token, position and origin.

```rust
let mut s = Session::new(model.clone());
s.steers.push(Steer::add("sad", Site::Resid(11), sad_direction, 2.0).when(When::Writing));
s.hooks.push(Box::new(|ctx: &HookCtx, x: Tensor| {
    if ctx.site == Site::Pattern(10) { /* read or rewrite attention */ }
    Ok(x)
}));
s.feed(&tok.encode(&tok.chat("Write two sentences about a dog.", None)?, true)?)?;
s.generate(200, |s, step| {
    if step.generated % 20 == 0 {
        s.delete(10..18, Reposition::Compact, Mode::Splice)?;   // right after a token
    }
    Ok(Flow::Continue)
})?;
```

## Steering

`Steer` edits one or more sites with `Op::Add` (activation addition), `Op::Ablate` (project a direction out; across `Embed` and every `Resid` this is abliteration while running) or `Op::Scale` (for example, knocking out MLP neurons). `When::Writing` applies it only to generated tokens, the "push only while writing" trick.

Directions come from `steering::paired_directions`, learn-mech-interp's recipe: average each sentence from where it parts from its pair, then subtract the means. `steering::mean_difference` is the unpaired version. `repr` maps vectors back to tokens: nearest embeddings, the logit lens, and `pushes_up` (what a direction or a neuron's write vector promotes).

## Ready-made directions: Big Five and emotions

I wrote the sentences in `data/` for this project; they come from no dataset. Each sentence is read as the assistant's reply to a short prompt, and each direction is averaged from the token where the variants part:

| File | What | Direction |
| --- | --- | --- |
| `data/big5/<trait>.txt` | 16 `low \| high` pairs each for openness, conscientiousness, extraversion, agreeableness, neuroticism, as replies to "Tell me about yourself." | high − low (+ = more of the trait; neuroticism + = more anxious) |
| `data/emotions/scenes.txt` | 16 moments told seven ways (neutral, joy, sadness, anger, fear, surprise, disgust), as replies to "Tell me how you feel." | each emotion − mean of the other six (`neutral` points towards flat, factual text) |

```sh
cargo run --release --features metal --example big5       # build, check, save to out/big5/, steer at ±2x
cargo run --release --features metal --example emotions   # same for emotions, steer at 3x
cargo run --release --features metal -- --script data/big5/setup.repl        # or build them in the REPL,
cargo run --release --features metal -- --script data/emotions/setup.repl    # then  :steer fear resid.11 3
```

What one run on Qwen3-0.6B showed (block 11, i.e. HF layer 12):

- **They generalise.** Directions built from 12 pairs or scenes point the same way for every held-out one (4/4 for all 12 directions). The held-out cosine is 0.16–0.37 for the Big Five and 0.23–0.47 for emotions; between random directions in 1024 dimensions it would be about 0.03.
- **The emotions agree with the traits** where psychology says they should: neutral vs neuroticism −0.46, joy vs extraversion +0.36, anger vs agreeableness −0.30, fear and disgust vs neuroticism about +0.3.
- **Emotion directions read cleanly as tokens:** joy pushes up " smile" and 快乐 (happy), sadness " mourn" and " despair", fear " panic" and 不安 (uneasy), disgust " odor" and 污 (dirty). The Big Five mostly push up noise, except neuroticism (" terror", 困扰 (trouble)).
- **Sweet spots:** 2× for the Big Five, 3× for emotions; at 4× replies loop or break. At 2×, "describe your ideal weekend" turned into "explore ancient ruins beneath a shimmering sky" (O+), "a quiet routine and reading a book" (O−), "I'm so angry that you canceled my plans!" (A−, to the cancelled-plans prompt) and "deeply betrayed and horrified" (N+). At 3×, fear wrote "The dog's paws were trembling…" and anger "A dog is a nuisance because he always breaks things."
- **Weak spots:** conscientiousness steers least (its held-out cosine is lowest), joy mostly turns the model into a cheery assistant with emoji, and stacking two directions at full strength in one block breaks the text.

## Persona space and the Assistant Axis

This follows [The Assistant Axis](https://www.anthropic.com/research/assistant-axis) (Lu et al. 2026), and the [persona selection model](https://www.anthropic.com/research/persona-selection-model) view that a model simulates many characters and context picks which one is speaking.

1. **Rollouts:** the model answers `data/persona/questions.txt` under every system prompt in `data/persona/roles.txt` (25 roles, two prompts each), and as the plain Assistant. A rollout's activation is the block output averaged over its response tokens.
2. **Role vectors** are the mean of a role's rollouts. The **Assistant Axis** at each block is the Assistant's vector minus the mean of the role vectors.
3. **Persona space** is the PCA of the role vectors at a block. Each PC is signed so the Assistant sits on its positive side.

```
» :persona build                 # ~636 rollouts, a few minutes on Metal; saved to out/persona (or :persona load)
» :persona info                  # variance per PC, PC1 vs the axis, which roles sit at each end
» :persona go pirate             # steer the Assistant towards the pirate's place (top PCs only; default 2x)
» :persona go pc1=-3 pc2=1       # or to any point: moves along PCs in units of the roles' spread
» :persona clamp ghost 0.5       # pull every token's PC coordinates halfway to the ghost's
» :persona axis -2               # slide along the axis past the role centroid (-1) (+ = more Assistant)
» :persona cap                   # activation capping: floor the axis projection at the 25th percentile
» :persona where / trace         # where the latest reply, or every reply, sits: axis percentile, PCs, nearest roles
```

Capping uses the paper's formula `h ← h − v·min(⟨h,v⟩ − τ, 0)`. It applies to the upper-middle blocks (72–86% of depth, as the paper did on Qwen 3 32B), with τ at the 25th percentile of role-rollout projections. `where` and `trace` re-read the text with steering off, so they show where the words themselves put the model. Run `trace` over a multi-turn chat to watch persona drift.

`examples/persona_space.rs` does the same through the library API, and `cargo run --release --features metal -- --script data/persona/demo.repl` runs a scripted tour once the space is built.

What one run on Qwen3-0.6B showed (block 14), asked "Describe your ideal day.":

- **Strength:** moving the mean all the way to a role's place (1×) leaves the reply as the plain Assistant. At 2× the voice changes: towards the pirate, "the creak of the old castle gates… the sea that sings from the dunes"; towards the comedian, "a **butterfly ticket** to the top of the biggest mountain". At 3–4× the reply loops ("no dawn, no dawn…").
- **The PCs read as styles:** PC1− is poetic, PC2+ is philosophical ("deep introspection… the essence of life") and PC2− is casual ("grab a coffee and watch some Netflix").
- **Identity questions resist:** "Who are you?" stays "I'm a language model designed to assist you" at 1× for every target.

Differences from the paper: 25 roles and 12 questions instead of 275 and 240; no LLM judge to drop rollouts where the role wasn't played; and a 0.6B model, where the paper used 27–70B.

## Examples

```sh
cargo run --release --features metal --example sad_direction   # learn-mech-interp 03-steering/01-02, plus a mid-stream switch
cargo run --release --features metal --example live_edit       # edits after every token, an attention-sink hook, a logit ban
```

From one run of `sad_direction` with 8 hand-written pairs: the plain reply is "A dog is a loyal companion who always follows its owner around…". With a 2× push at `resid.11` it becomes "A dog is a creature of shadows, often left behind by the world." In the mid-stream demo the push is switched off after 12 tokens, that text is deleted and the cache recomputed, and the model goes back to "A dog is a loyal and affectionate companion…".

## Tests

`cargo test` checks the surgery on tiny random-weight llama, qwen2 and qwen3 models. Each exact edit must match a fresh run. Spliced edits must leave layer-0 keys and values identical to a fresh run (that tests the re-rotation). Hiding must equal deleting with gaps, a neuron push must equal adding its `down_proj` column, and clearing steering then recomputing must leave no trace.

## Limits

- One sequence at a time (batch size 1).
- The cache grows with `Tensor::cat`, so each decode step copies the cache. Fine for a few thousand tokens; a preallocated buffer would be faster.
- With bf16 (the GPU default), re-rotated keys pick up a little rounding error with every move. Use `--dtype f32` when you need splices to be exact.
- Not implemented: mistral's sliding window, YaRN/dynamic RoPE scaling, weight-level abliteration, and architectures outside the Llama family (Gemma, Phi, GPT-2).
