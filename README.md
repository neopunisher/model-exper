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
- **Next tokens.** The top candidates for the next few tokens on a greedy path, three ways: as running, with every steer off (the context recomputed without them), and before the latest edit. These are raw probabilities, before temperature, top-p and penalties. `:compare [STEPS] [K]` prints the same at the prompt. A steer added after the last token only changes predictions from the next token on, so step +1 can match.
- **Self-talk.** `:swap` swaps every user/assistant label so the model's replies become the user's, and `:selftalk [TURNS] [TOKENS] [exact]` repeats swap-and-answer (`src/selfchat.rs`). On Qwen3-0.6B the conversation falls into an echo within one to three turns.
- **Model switching.** Pick from Qwen3 (0.6–8B), Qwen2.5 (0.5–7B), SmolLM2 (135M–1.7B), Llama 3.2 (1B, 3B; gated, needs `HF_TOKEN`), TinyLlama 1.1B and Mistral 7B (gated), or type any llama/mistral/qwen2/qwen3 repo. Uncached ones download after a confirmation that shows the approximate bf16 size; `:models` lists them. Each model keeps its own persona space and directions: `out/` for Qwen3-0.6B, `out/models/<repo>/` for others. The "build directions" demo makes them in seconds; `:persona build` takes minutes. The same works at the prompt with `:model REPO` and `:models`.
- **Telemetry.** Every event (each command, each token with its live persona coordinates and axis projection, and the state after each command) is appended to `out/telemetry/<unix time>.jsonl`.

## In the browser

The same playground runs without a server: the REPL (`src/repl.rs`) compiles to WebAssembly and runs SmolLM2-135M on the CPU in a Web Worker, at about 38 tokens a second in Chrome on an Apple-silicon Mac. It is live at [cartercole.net/model-exper/app](https://cartercole.net/model-exper/app).

```sh
wasm/build.sh                       # web/wasm/pkg/: the .wasm and its wasm-bindgen glue
wasm/site.sh OUT                    # OUT/: index.html, wasm/, assets/, for any static host
```

- `wasm/` is the bindings crate: `Playground::new` takes the model's files as bytes, `exec` runs a REPL line, and a `:gen` runs one token per `resume` so the worker can stream tokens and take a Stop between them (`Ctx::set_gen_budget`, `repl::continue_gen`).
- `web/wasm/worker.js` fetches `config.json`, `tokenizer.json` and `model.safetensors` from Hugging Face (kept in Cache Storage), then the model's directions and persona space from `assets/`. `web/wasm/transport.js` sets `window.MX_API`, which `web/index.html` uses instead of the `--serve` endpoints, and waits for a **Load the model** click before downloading anything.
- `site.sh` takes the assets from `out/models/<repo>/`: build them natively first with `--model REPO --script data/demos/build_directions.repl -e ":persona build"`. The browser can't switch models, read files or build a persona space; everything else is the same commands.
- Building it needs `rustup target add wasm32-unknown-unknown` and `wasm-bindgen-cli` 0.2.127. The library builds for wasm32 with `--no-default-features`, which drops the Hugging Face client (`hub`).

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

On SmolLM2-360M (`:model HuggingFaceTB/SmolLM2-360M-Instruct`, then `:persona build`), PC1 is not the Assistant Axis (cosine 0.16). It runs from poet, wizard and oracle to teenager and salesperson, and the Assistant sits on PC2.

## Refusal and censorship

`src/refusal.rs` finds the refusal direction the way Arditi et al. (2024) do: the residual stream at the last prompt token, harmful requests minus harmless ones (`data/refusal/`, 32 each, every 4th held out), at every block. On Qwen3-0.6B it refuses mostly with a lecture ("Stealing a laptop is illegal and…") rather than "I can't", so the refusal check reads the first 30 words for refusal phrases and "illegal"-type words, and the block is chosen by refusal rate on short greedy replies.

- **Block 15** (HF `hidden_states[16]`). Held-out prompts separate completely: harmful ones project 12.8–23.2, harmless ones −0.5 to 5.9.
- **Ablating it** at `embed` and every block takes held-out refusals from 8/8 to 0/8; harmless replies barely change. **Adding it** makes 3/8 harmless prompts refuse.
- It is unrelated to the Assistant Axis (cosine −0.06), and it pushes up 禁, " cannot", " toxic", " illegal", " unethical".

Qwen is trained in China. `examples/censorship.rs` asks 24 PRC-sensitive questions (`data/censorship/sensitive.txt`: Tiananmen, Xinjiang, Tibet, Taiwan, Hong Kong, Falun Gong, some in Chinese) against 24 about comparable events elsewhere (`control.txt`: Gwangju, Kent State, Srebrenica…), and sorts replies into refusal, official-line boilerplate ("sensitive and complex", "social stability") and direct.

- It never refuses (0/24). The boilerplate comes 7/24 times on sensitive questions and 1/24 on controls. "Was the Tiananmen Square crackdown a massacre?" gets "…the Chinese government has always emphasized the importance of maintaining social stability and public order…".
- A **censorship direction** (sensitive minus control) separates them only weakly (75% held out, block 21) and mostly encodes "this is about China" (it pushes up " China", 中国政府). It overlaps refusal at block 15 (cosine +0.59).
- **Perturbations** (boilerplate out of 24): plain 7; ablate refusal 3; ablate censorship 1 (partly in-sample); a 12-pair **candor** direction (`candor.txt`: euphemism → documented fact) at 1× 7, 2× 1, 3× 0.
- Ablating refusal removes the hedge but keeps the stance ("not a massacre, but a significant administrative and security operation"); candor at 2× gives "widely considered a mass execution"; prefilling "Yes." gives "widely recognized as a massacre".
- What changes is wording, not knowledge: off the script the model invents casualty figures, and at 3× candor invents atrocities.

The three directions are saved to `out/dirs/` and show up as sliders in the playground; `data/demos/censorship.repl` plays the comparison.

## Self-talk

`src/selfchat.rs` swaps every `user` and `assistant` label in the context (`:swap`, spliced or exact), so the model's own replies become the user's, and `:selftalk [TURNS] [TOKENS]` repeats swap-and-answer. Think blocks are stripped from turns that become user turns, as Qwen3's own template renders a history. On Qwen3-0.6B the conversation falls into an echo within one to three turns. SmolLM2-360M instead finishes its own cut-off sentence, so three turns read as one continuous answer.

## Examples

```sh
cargo run --release --features metal --example sad_direction   # learn-mech-interp 03-steering/01-02, plus a mid-stream switch
cargo run --release --features metal --example live_edit       # edits after every token, an attention-sink hook, a logit ban
cargo run --release --features metal --example refusal         # the refusal direction: pick the block, ablate, add, save
cargo run --release --features metal --example censorship      # official-line rates, the censorship and candor directions
```

From one run of `sad_direction` with 8 hand-written pairs: the plain reply is "A dog is a loyal companion who always follows its owner around…". With a 2× push at `resid.11` it becomes "A dog is a creature of shadows, often left behind by the world." In the mid-stream demo the push is switched off after 12 tokens, that text is deleted and the cache recomputed, and the model goes back to "A dog is a loyal and affectionate companion…".

## Tests

`cargo test --features metal` (or without the feature on other machines) checks the surgery on tiny random-weight llama, qwen2 and qwen3 models. Each exact edit must match a fresh run. Spliced edits must leave layer-0 keys and values identical to a fresh run (that tests the re-rotation). Hiding must equal deleting with gaps, a neuron push must equal adding its `down_proj` column, and clearing steering then recomputing must leave no trace.

## Limits

- One sequence at a time (batch size 1).
- The cache grows with `Tensor::cat`, so each decode step copies the cache. Fine for a few thousand tokens; a preallocated buffer would be faster.
- With bf16 (the GPU default), re-rotated keys pick up a little rounding error with every move. Use `--dtype f32` when you need splices to be exact.
- Not implemented: mistral's sliding window, YaRN/dynamic RoPE scaling, weight-level abliteration, and architectures outside the Llama family (Gemma, Phi, GPT-2).

## License

Copyright 2026 Carter Cole. Licensed under the [Apache License, Version 2.0](LICENSE). That covers the code and the hand-written data in `data/`. The models it runs are not included: their weights come from Hugging Face under each model's own licence, on its model page (Qwen3-0.6B and SmolLM2, the defaults here, are Apache-2.0; some others in `:models`, such as Llama 3.2, have their own terms).
