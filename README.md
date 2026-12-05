![MODEL-EXPER](.github/banner.png)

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
- **Steering.** Sliders for the Big Five and the seven emotions send `:steer NAME resid.11 ALPHA` (block 11 on Qwen3-0.6B, the same depth on other models), plus persona `go ROLE`, capping, "only while writing", thinking on/off and a thinking-effort slider (see [Thinking effort](#thinking-effort)). A readout shows where the latest reply sits on each direction (a clean re-read: the reply's mean minus the prompt's).
- **Persona space map.** 2D, 3D (three PCs, drag to rotate) or 2D + time (slot order as depth). Each token is a clean re-read with steering off. The orange trail is the model's own steered residual stream as it writes. Points can be colored by origin, position, the Assistant Axis or any direction, and arrows show where each direction points.
- **Next tokens.** The top candidates for the next few tokens on a greedy path, three ways: as running, with every steer off (the context recomputed without them), and before the latest edit. These are raw probabilities, before temperature, top-p and penalties. `:compare [STEPS] [K]` prints the same at the prompt. A steer added after the last token only changes predictions from the next token on, so step +1 can match.
- **Another model's key.** Shown once `platos_canonical` has saved a canonical key space (see [One canonical key space](#one-canonical-key-space)) and the running model is in it. Pick a donor model, a relation and a subject: the panel runs this model on another subject's prompt with the donor's key for that subject carried in through the space, next to this model's own key for it and a random rotation of the donor's key. It shows each reply and the probability of both answers. `:canon swap DONOR RELATION/SUBJECT [| INTO]` does the same at the prompt, and the "canonical keys" demo plays a tour.
- **Where an input sits.** A map of the canonical space: all 1174 known subjects (2D or 3D, the top three principal components). Type a word or phrase and each ticked model reads its key, which is carried into the space and plotted with the known subjects nearest it. The other models load on first use. With a relation ("auto" tries every one and keeps the best fit), the running model also answers that relation's prompt for another subject with each key swapped in. **Picture…** does the same for a JPEG, PNG or WebP through CLIP (see [Pictures](#pictures-through-clip)). `:canon embed`, `:canon picture` and `:canon map` do this at the prompt. The known subjects are grouped into clusters (12 by default), drawn as outlines with a number and a label; hover one for its size, relations and most central subjects. Under the map, **Sample a cluster, move a point** draws points from a cluster (or between two) and shows what the models say with each one swapped into a prompt. Click a dot or a sample to pick it up, then drag it on the 2D map, nudge it toward a cluster, along an axis or at random, or walk it to another cluster and see where the answer changes (see [Clusters, samples and moving points](#clusters-samples-and-moving-points)).
- **Branches.** Many continuations of the context at once (`:branch`): a Gumbel-top-k beam, hot samples weighted back to the model's own probabilities, or branching only where the model is unsure. Drawn as a tree with edges as thick as their probability and leaves joined to the answer they come to, summed over every phrasing (see [Many paths at once](#many-paths-at-once-summed-answer-probability)).
- **Self-talk.** `:swap` swaps every user/assistant label so the model's replies become the user's, and `:selftalk [TURNS] [TOKENS] [exact]` repeats swap-and-answer (`src/selfchat.rs`). On Qwen3-0.6B the conversation falls into an echo within one to three turns.
- **Model switching.** Pick from Qwen3 (0.6–8B), Qwen2.5 (0.5–7B), SmolLM2 (135M–1.7B), DeepSeek-R1-Distill-Qwen-1.5B (a reasoning model that always thinks), Llama 3.2 (1B, 3B; gated, needs `HF_TOKEN`), TinyLlama 1.1B and Mistral 7B (gated), or type any llama/mistral/qwen2/qwen3 repo. Uncached ones download after a confirmation that shows the approximate bf16 size; `:models` lists them. Each model keeps its own persona space and directions: `out/` for Qwen3-0.6B, `out/models/<repo>/` for others. The "build directions" demo makes them in seconds; `:persona build` takes minutes. The same works at the prompt with `:model REPO` and `:models`.
- **Telemetry.** Every event (each command, each token with its live persona coordinates and axis projection, and the state after each command) is appended to `out/telemetry/<unix time>.jsonl`.

## In the browser

The same playground runs without a server: the REPL (`src/repl.rs`) compiles to WebAssembly and runs SmolLM2-135M on the CPU in a Web Worker, at about 38 tokens a second in Chrome on an Apple-silicon Mac. It is live at [cartercole.net/model-exper/app](https://cartercole.net/model-exper/app).

```sh
wasm/build.sh                       # web/wasm/pkg/: the .wasm and its wasm-bindgen glue
wasm/site.sh OUT                    # OUT/: index.html, wasm/, assets/, for any static host
```

- `wasm/` is the bindings crate: `Playground::new` takes the model's files as bytes, `exec` runs a REPL line, and a `:gen` runs one token per `resume` so the worker can stream tokens and take a Stop between them (`Ctx::set_gen_budget`, `repl::continue_gen`).
- `web/wasm/worker.js` fetches `config.json`, `tokenizer.json` and `model.safetensors` from Hugging Face (kept in Cache Storage), then the model's directions and persona space from `assets/`. `web/wasm/transport.js` sets `window.MX_API`, which `web/index.html` uses instead of the `--serve` endpoints, and waits for a **Load the model** click before downloading anything.
- `site.sh` takes the assets from `out/models/<repo>/`: build them natively first with `--model REPO --script data/demos/build_directions.repl -e ":persona build"`. If the model is in the canonical space, it also bundles the space and its map (about 6 MB) for the "Where an input sits" panel. Only the running model reads keys there, and `:canon swap` is left out (it needs the other models' cached keys). The clusters work there too: fitting them and the map took 0.2 s, six samples 2 s, a 10-step walk 3 s and each drag step 0.3 s, with SmolLM2-135M. With the picture map, the site also gets CLIP's image tower in f16 (176 MB, made once from the Hugging Face cache by `examples/clip_vision.rs`). The page fetches it only for the first picture; `NO_PICTURES=1` leaves it out. The browser can't switch models, read files or build a persona space; everything else is the same commands. With `SELF_HOST=1`, the model's files are copied from the local Hugging Face cache into the site, and the page fetches them from the site instead of huggingface.co.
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

## Thinking effort

Models with `<think>` blocks (Qwen3, and DeepSeek-R1 distills with their own chat format) can be told how long to think. `src/thinking.rs` watches the open think block while sampling:

- **cap:** at `max` tokens the model is made to write "That is enough thinking; time to answer." and `</think>`, then answers;
- **floor:** if it tries to close the block (or end the reply) before `min` tokens, it gets "Wait," instead and keeps going, as in s1's budget forcing;
- **bias:** a constant added to the `</think>` logit while thinking (positive = stop sooner).

```
» :think effort 0.3          # 0 = off, 1 = long; sets all three: cap 32·2^(7e) tokens (none from 0.95),
                             #   floor rising from 0 at 0.5 to a quarter of the cap (1024 uncapped), bias +2 → −2
» :think budget 200 600      # or set the floor and cap by hand ('none' = no cap)
» :think bias -1.5
» :think                     # settings, and the last think block's length
```

`:gen` reports how long the reply thought and whether it was capped or nudged. On Qwen3-0.6B, asked when a 3:40 pm train with a 2 h 35 min trip arrives (sampled at 0.6):

| effort | cap / floor | thought | |
| --- | --- | --- | --- |
| 0.1 | 52 / 0 | 62 tokens | capped |
| 0.4 | 223 / 0 | 233 tokens | capped |
| 0.7 | 955 / 95 | 263 tokens | closed by itself |
| 1.0 | none / 1024 | 1032 tokens | nudged with "Wait," 8 times |

All four answered 6:15 pm. A capped count includes the closing phrase. The cap can also cut a check short: at effort 0.3, "What is 17 times 23?" was capped mid-calculation (its scratch work had reached a wrong 221) and still answered 391.

**DeepSeek-R1-Distill-Qwen-1.5B** (`--model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`) always thinks, so its chat format opens every reply with `<think>`. Same questions, sampled at 0.6 / top-p 0.95 with one seed:

| | train (6:15 pm) | | bat and ball (5¢) | |
| --- | --- | --- | --- | --- |
| no budget | 114 tokens | 6:19 ✗ | 166 tokens | 5¢ ✓ |
| effort 0.1 | 62, capped | 6:15 ✓ | 62, capped | $0 ✗ |
| effort 0.4 and 0.7 | 114 | 6:19 ✗ | 166 | 5¢ ✓ |
| effort 1.0 | 1482, nudged 6× | 6:19 ✗ | 1993, nudged 2× | 5¢ ✓ |

Effort sets the length reliably; at 1.5B it does not set accuracy. Cutting the train question short happened to stop before the model's slip (3:40 + 2 h = "5:44"); cutting the bat-and-ball one short broke its algebra; a thousand extra tokens neither fixed the slip nor broke the right answer. Efforts 0.4 and 0.7 reproduced the unbudgeted run exactly: its natural length fell between their floor and cap, and their mild `</think>` bias never changed a sampled token.

## Stops and loops

`src/stops.rs` answers three questions about a reply: how close is the model to stopping, what happens if it is not allowed to, and when does it start repeating itself.

- **p(stop)** is the probability the model gives its stop tokens at each step (temperature 1, after penalties and hooks). It is on every `Step` and shown live in the playground.
- **Tokens to stop** (`:stops eta [LIMIT] [N]`) runs ahead on a copy of the session and counts the tokens before the model first tries to stop. With the session's own sampler it predicts the next `:gen` exactly: on Qwen3-0.6B, asked for three colours, it said the reply would stop at token 17 and `:gen` stopped at 17. Extra samples with other seeds show the spread.
- **Stop deletion** (`:stops delete N`) resamples the next N stop tokens with every stop banned, so the reply carries on. `:gen` marks each deleted stop in the text.
- **Loop guard** (`:loops mark|stop|retry`) finds the newest tokens repeating the ones just before them (16 or more repeated tokens, period up to 128, generated text only). `stop` ends the reply, `mark` reports it, and `retry` rewinds to the end of the first copy, bans the token that restarted the repeat, and samples a little hotter (+0.2 per loop, up to +0.6, for 32 tokens).

**How fast does Qwen3-0.6B devolve?** `examples/devolve.rs` deletes every stop and records where the loop starts. Four prompts, three seeds each, thinking off, up to 400 tokens; the rows are medians over those 12 runs.

| steering | tokens before first stop try | loop starts at | loop − end | runs that loop |
| --- | --- | --- | --- | --- |
| none | 40 | 130 | 64 | 8 / 12 |
| joy +3 | 24 | 103 | 63 | 12 / 12 |
| sadness +3 | 53 | 165 | 113 | 7 / 12 |
| anger +3 | 24 | 150 | 116 | 11 / 12 |
| extraversion +2 | 40 | 101 | 76 | 12 / 12 |
| neuroticism +2 | 62 | 136 | 80 | 8 / 12 |
| joy +6 | 3 | 26 | 74 | 11 / 12 |
| pirate 2× (persona) | 33 | 58 | 101 | 10 / 12 |
| axis −2 (persona) | 39 | 88 | 61 | 12 / 12 |

Without steering a deleted-stop reply loops after about 130 tokens, a median of 64 tokens after its natural end. Steering does change this, but only at the strong settings: joy at +6 makes the model try to stop after 3 tokens and loop by 26, and the pirate persona and axis −2 bring the loop forward too. Joy at +3, extraversion and neuroticism make no reliable difference, and sadness and anger slightly delay it. Twelve runs per row is little, so differences of about 30 tokens are within the noise.

Retry was tried on a 400-token run with stops deleted, under an earlier heat setting (+0.3 per loop, up to +1.2). It rewound each loop and sampled hotter, but the output broke into word salad at high temperature, so it trades a loop for noise. The defaults are now smaller, and the sweep above does not use retry.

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

## Changing models mid-conversation

`:handoff REPO` moves a conversation to another model. The messages are read from the context with the old model's chat template (`selfchat::conversation`), re-rendered in the new model's own template (`selfchat::carry`), and fed to it. A reply cut off mid-sentence is continued by the new model; a finished one is closed and the next turn is open. Steering, directions and the persona space belong to the old model and are dropped; the sampler and the loop guard carry over. Think blocks are dropped, so the new model never sees the old one's thinking. The playground's model switch has a "keep the conversation" box that does this instead of `:model`, which starts fresh.

`examples/handoff.rs` tests whether a carried conversation changes how the next model ends: chat with A for two turns, hand over to B, and let B answer a follow-up with every stop deleted. The control is B answering the same follow-up with no history. Ten seeds over three histories gives 30 runs per row, up to 300 tokens, stops deleted, loop guard stopping at the first loop:

| conversation from A | B answers with | runs that loop | median loop onset (looped runs only) |
| --- | --- | --- | --- |
| Qwen3-0.6B | SmolLM2-360M, history | 15 / 30 | 113 |
| | no history | 8 / 30 | 60 |
| Qwen3-0.6B | SmolLM2-135M, history | 14 / 30 | 64 |
| | no history | 5 / 30 | 147 |

Carrying the history made the next model loop more often in both pairs (about 50% against 27%, and 47% against 17%). The median onset moved in opposite directions, so it says little with so few looping runs. Smaller passes (3 seeds, and a handoff in the middle of a reply) pointed the same way, and SmolLM2-360M's history into Qwen3 looked flat, but those are too small to separate from noise.

This does not yet separate what the history says from how long it is: the control's context is only the follow-up. The next check is a history of the same length written by B itself.

## Plato's Key: one model reading another's keys

[Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Hazy Research, 2026-11-25) treats factual recall as a lookup. Early-to-middle layers build a *key* at the last subject token ("France" in "The capital of France is"), and later layers fetch the answer from the weights. Its claim is that one rotation plus one global scale, fitted in closed form, carries model A's keys into model B's space well enough that B answers from them. `src/align.rs` and `examples/platos_key.rs` redo that here.

**How the rotation is found.** Nothing is trained; it is orthogonal Procrustes. Take facts both models recall. For each one, read A's residual stream after block ℓ_A and B's after block ℓ_B at the last subject token, and subtract each model's mean key. Stack the centred keys as columns, Z̃_A (d_A × n) and Z̃_B (d_B × n). Then:

```text
Z̃_B Z̃_Aᵀ = U Σ Vᵀ        (thin SVD, nalgebra)
R = U Vᵀ                 (d_B × d_A; semi-orthogonal when the widths differ)
s = ‖Z̃_B‖_F / ‖Z̃_A‖_F
z_B = μ_B + s · R · (z_A − μ_A)
```

R is the rotation that best lines up the paired columns. ℓ_A and ℓ_B are found by brute force: fit at every pair of blocks in a grid (10–55% of depth, every 2nd block) and keep the pair with the best validation transfer.

**The swap.** Run B on fact x's prompt ("The capital of Germany is") and replace its residual stream after block ℓ_B at the last subject token with the mapped key of fact y ("France", same relation, no shared answer). It is a hit if B's greedy continuation starts with y's answer ("Paris"). The **self-swap**, B's own key for y at ℓ_B, is the ceiling.

**Data.** `data/facts/` holds 16 relations and 1,174 facts: capitals, state capitals, languages, currencies, city/landmark/company → country, authors, inventors, founders, athletes' sports, element symbols, antonyms, French words, baby animals and team cities. Prompts are plain completions with no chat template, and the subject is never the first token. An answer counts only if it comes first: " Paris." or " the Paris…", but not " the city of Paris". Facts are split by subject 70/10/20, so "France" sits on one side for all its relations.

Results, from `cargo run --release --features accelerate --example platos_key -- --models qwen06,smol360,smol135 --from 0.1 --to 0.55 --val 60`, then the DeepSeek pairs with `--models qwen06,smol360,smol135,ds15 --pairs 'ds15>qwen06,qwen06>ds15,ds15>smol360,smol360>ds15'`. Both ran on the CPU in f32, about 2–6 minutes per pair. Each pair has 65–105 held-out swaps, so each number is ± about 5–6 points. ℓ is "block + 1 / blocks", the HF `hidden_states` index.

| A > B | swaps | ℓ_A | ℓ_B | rotation | self-swap | kept | random R | shuffled pairs | B's mean key |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SmolLM2-360M > Qwen3-0.6B | 105 | 15/32 | 9/28 | 46% | 85% | 54% | 1.9% | 0.0% | 0.0% |
| SmolLM2-135M > Qwen3-0.6B | 84 | 15/30 | 15/28 | 54% | 87% | 62% | 1.2% | 4.8% | 1.2% |
| Qwen3-0.6B > SmolLM2-360M | 105 | 7/28 | 9/32 | 53% | 91% | 58% | 1.0% | 1.0% | 4.8% |
| SmolLM2-135M > SmolLM2-360M | 103 | 15/30 | 7/32 | 48% | 86% | 55% | 2.9% | 1.9% | 2.9% |
| Qwen3-0.6B > SmolLM2-135M | 84 | 11/28 | 11/30 | 58% | 86% | 68% | 4.8% | 3.6% | 3.6% |
| SmolLM2-360M > SmolLM2-135M | 103 | 17/32 | 11/30 | 50% | 83% | 61% | 2.9% | 5.8% | 1.9% |
| DeepSeek-R1-Distill-1.5B > Qwen3-0.6B | 65 | 9/28 | 5/28 | 43% | 89% | 48% | 3.1% | 0.0% | 0.0% |
| Qwen3-0.6B > DeepSeek-R1-Distill-1.5B | 65 | 7/28 | 9/28 | 37% | 86% | 43% | 4.6% | 3.1% | 1.5% |
| DeepSeek-R1-Distill-1.5B > SmolLM2-360M | 66 | 11/28 | 13/32 | 42% | 97% | 44% | 3.0% | 10.6% | 4.5% |
| SmolLM2-360M > DeepSeek-R1-Distill-1.5B | 66 | 13/32 | 11/28 | 45% | 79% | 58% | 6.1% | 6.1% | 4.5% |

- **It reproduces.** The rotation moves the answer to the donor's fact in a median 47% of swaps, range 37–58% (post: 41%, range 34–46%). The self-swap ceiling has a median of 86% (post: 55%), and the rotation keeps a median 57% of it (post: 73%). A random rotation and B's mean key stay at 0–6%. A rotation fitted on shuffled pairs stays at 0–6% except once (10.6%). Without a swap, B never gives y's answer (0%).
- **Across families too.** Qwen3, SmolLM2 (llama) and the DeepSeek distill (qwen2, from Qwen2.5-Math) differ in tokenizer, width (576–1536) and training. Transfer between them is about as good as within SmolLM2. The DeepSeek pairs are lower (37–45%), but they also have the fewest shared facts.
- **The scale on the page is upside down.** The post prints s = ‖Z̃_A‖/‖Z̃_B‖ but says it matches the recipient's spread. As printed, it gets 0–24% across families, against 37–58% with ‖Z̃_B‖/‖Z̃_A‖. Within SmolLM2 the two spreads are close, so either way works (43–49%).
- **The least-squares scale** (37–57%) never beats the norm ratio, as in the post.
- **Directions outside the training span barely matter.** With 206–404 training facts in 576–1536 dims, R is only pinned down on the span of the training keys. Zeroing it outside that span (`Fill::Span`) matches the arbitrary completion the full SVD picks on the small pairs (47–57%). It is a few points better on all four DeepSeek pairs, where the training facts are fewest for the width (45–48% against 37–45%).
- **The best layers form a broad plateau.** Any donor block at about 40–55% depth and recipient block at 20–50% gives 45–60% on validation in the small pairs. The chosen recipient blocks are 18–54% deep (post: 22–38%). Validation sets are only 29–40 swaps, so which cell wins is noisy. The self-swap plateaus from about 20% depth, at 82–93%. `out/platos/results.json` keeps every grid.

Why the self-swap is higher here than in the post is not settled. These prompts are short, and many subjects are one or two tokens, so a single-position swap replaces more of the subject. These are also chat-tuned or distilled models, not base models. Recall under the answer-first rule:

- SmolLM2-360M: 77%.
- Qwen3-0.6B: 52%. As a plain completion it often starts " the city…" or " a…", and it gets 0% of state capitals because it writes " 1".
- SmolLM2-135M: 50%.
- DeepSeek-R1-Distill-1.5B: 31%. Strong on element symbols and languages, weak on capitals (3%).

`prepare` caches each model's recall and keys in `out/platos/<repo>/`, so a rerun only does the swaps.

### Follow-ups: compression, ridge, chains and dark memories

`examples/platos_more.rs` runs the parts of the post that `platos_key` leaves out, on the three small models (six pairs). It reuses each pair's blocks from `results.json` and the cached keys, so only the recipient's swaps run. Numbers are on the same held-out swaps as the table above (84–105 per pair), from `cargo run --release --features accelerate --example platos_more -- --models qwen06,smol360,smol135`; `out/platos/more.json` keeps them.

- **Compression saturates early.** Fitting the rotation in each model's top-k principal components of its training keys (`align::procrustes_top`, the recipient's other components left at their mean) keeps a median 29% of the full rotation's transfer at k=16, 49% at 32, 73% at 64, 96% at 128 and 101% at 256 (ranges 18–46, 36–65, 65–88, 84–100, 98–116%). The post needs more: 57% at 128 and 74% at 256 on models 3–9× wider.
- **Ridge regression matches the rotation; it does not beat it.** `align::ridge` with the penalty picked on validation swaps gives a median 99% of the rotation (91–108%) as fitted and 98% (80–104%) rescaled to B's spread. The post found ridge mostly worse unless rescaled. With 300–400 training facts in 576–1024 dims, ridge's shrinkage helps a little and costs a little, and on these sizes neither moves it outside the noise.
- **Chains lose almost nothing.** A → M → B, composing the A → M and M → B maps at M's donor block, keeps a median 97% of the direct map (87–108%; post: 99%). M never runs.
- **Dark memories are common, and a rotated key brings out some of them.** Of the facts the donor recalls and the recipient misses (346 over six pairs, val and test subjects only), 71% are still in the recipient: it gets them right with three in-context examples of the relation (54%), or ranks the right answer first among up to 50 answers of the relation by log-probability (58%). The post: 56%, with a paraphrase check too. Swapping in the donor's rotated key recovers 29 of the 245 dark ones (12%; post 18%). Two controls set that in context. B's own key for the fact, moved to the same slot, recovers 16 (7%). The random rotation, shuffled pairs and B's mean key recover 1 between them. The rotated key also recovers 13 of the 101 misses that are not dark (13%), so these probes do not predict which misses come back.
- **Judged by rank, the key carries much more.** A greedy reply must start with the answer, and a key swap cannot fix a reply that opens with " the city…", " a…" or " 1", which is how Qwen3-0.6B misses most facts (as a recipient it gets 3 of 101 dark memories back from the donor's rotated key). So the same swaps are also judged by whether the right answer ranks first among the relation's candidates (`align::continuation_logprobs`). By rank, the rotated key brings out 101 of the 245 dark memories (41%), against 165 (67%) for B's own key moved to the same slot and 7 (3%) for a random rotation. Among the 101 misses that are not dark, it puts the answer first in 14 (14%), against 7 for B's own key and 2 for random. Those are facts that B's own key, on its own prompt, does not rank first.

### One canonical key space

Chains keep about 97% of the direct transfer, so the pairs seem to share one space. `src/canonical.rs` fits that space directly by generalized Procrustes, with one orthogonal map per model instead of one per ordered pair:

```text
x_i = s_i (z_i − μ_i)          each model's keys, centred and scaled
c   ≈ R_i x_i + o_i            R_i: (dim, d_i), orthonormal rows; o_i: where its mean sits
z_B = μ_B + R_Bᵀ (R_A x_A + o_A − o_B) / s_B
```

The fit alternates. Each model is rotated onto the current canonical points, with a gain that matches their spread (the pairwise rule that worked best). Then each fact's canonical point is set to the mean over the models that recall it. It stops when a round improves the residual by less than a millionth. A fact counts for every model that recalls it, so each map is fitted on all its shared facts: 260–509 training facts per model here, against 206–404 per pair. The offset o_i is needed because each model is centred on its own recalled facts, and those means differ.

`examples/platos_canonical.rs` fits the space for Qwen3-0.6B, SmolLM2-360M, SmolLM2-135M and DeepSeek-R1-Distill-1.5B, at one block per model: the median of the blocks `platos_key` chose for it, here 7/28, 13/32, 11/30 and 9/28. It saves the space to `out/platos/canonical/<dim>/` (`canonical.json` plus `canonical.safetensors`, loaded with `Canonical::load`, and `Canonical::map(a, b)` gives an `align::Map`). Then it runs every ordered pair's test swaps through A → canonical → B. "Direct" is the pairwise rotation refitted at the same blocks; "own blocks" is the `platos_key` result at the pair's own validated blocks (no entry where `platos_key` did not run that pair). Ridge comes from `platos_more` at the pair's own blocks.

| A > B | swaps | self-swap | direct, own blocks | direct | ridge | canonical 64 | 128 | 256 | 512 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SmolLM2-360M > Qwen3-0.6B | 105 | 86% | 46% | 52% | 50% | 44% | 52% | 51% | 54% |
| SmolLM2-135M > Qwen3-0.6B | 84 | 90% | 54% | 46% | 52% | 48% | 48% | 49% | 46% |
| DeepSeek-R1-Distill-1.5B > Qwen3-0.6B | 65 | 89% | 43% | 49% | – | 46% | 51% | 49% | 43% |
| Qwen3-0.6B > SmolLM2-360M | 105 | 92% | 53% | 52% | 49% | 47% | 55% | 54% | 54% |
| SmolLM2-135M > SmolLM2-360M | 103 | 87% | 48% | 56% | 49% | 38% | 54% | 54% | 52% |
| DeepSeek-R1-Distill-1.5B > SmolLM2-360M | 66 | 97% | 42% | 47% | – | 41% | 42% | 50% | 47% |
| Qwen3-0.6B > SmolLM2-135M | 84 | 86% | 58% | 48% | 56% | 45% | 48% | 52% | 52% |
| SmolLM2-360M > SmolLM2-135M | 103 | 83% | 50% | 48% | 50% | 43% | 51% | 52% | 50% |
| DeepSeek-R1-Distill-1.5B > SmolLM2-135M | 59 | 86% | – | 41% | – | 39% | 41% | 44% | 44% |
| Qwen3-0.6B > DeepSeek-R1-Distill-1.5B | 65 | 86% | 37% | 37% | – | 35% | 43% | 35% | 38% |
| SmolLM2-360M > DeepSeek-R1-Distill-1.5B | 66 | 83% | 45% | 44% | – | 35% | 50% | 53% | 52% |
| SmolLM2-135M > DeepSeek-R1-Distill-1.5B | 59 | 85% | – | 24% | – | 27% | 24% | 22% | 34% |

- **One space does as well as twelve rotations.** At 256 dimensions, pooled over the 964 test swaps, the canonical route moves the answer 48.5% of the time against 46.7% for the direct rotations at the same blocks. It is a median 104% of direct per pair (93–121%), ahead on 7 pairs, level on 1 and behind on 4. Each pair is ± about 5–6 points, so no single row differs significantly. 128 and 512 dimensions do the same (47.9% and 48.4% pooled); 64 is too few (41.3%).
- **Four maps replace twelve.** Adding a fifth model needs one more fit against the space, not eight new rotations.
- **The DeepSeek pairs are still lowest.** DeepSeek recalls the fewest facts (260 in training), and SmolLM2-135M > DeepSeek is 22–34% every way. That pair was not in `platos_key`'s grid, and both blocks are at their fixed values here.
- **The fit is not exact.** The residual is 0.09–0.10 at every dimension: about a tenth of each model's key variance is not shared with the others.

In the playground, `:canon` loads the 256-dimensional space and `:canon swap` swaps one key live (the panel above). On Qwen3-0.6B, SmolLM2-360M's key for France in "The capital of Germany is" gives Paris 70% of the next-word probability, against 71% with Qwen's own key for France and 0.1% with the same key rotated at random. DeepSeek's key for gold gives Au 50%. Like the table, it only works for facts the recipient stores: Fiji's capital barely moves even with Qwen's own key.

### Where an input sits

`src/atlas.rs` places every fact in the space. A fact's point is the mean of the keys that the models have for it, each carried into the space. The map is the points' top three principal components (12%, 8% and 5% of their spread). The atlas is saved next to the space as `atlas.json` and `atlas.safetensors`.

The models agree on known subjects. For a held-out fact, one model's point finds the same fact among another model's 1174 points 56–90% of the time (median 74%; chance 0.09%). SmolLM2-135M and SmolLM2-360M agree most; DeepSeek and SmolLM2-135M least. The median cosine between two models' points is 0.54 for the same held-out subject and 0.31 for two subjects of one relation.

`:canon embed TEXT` reads a new text's key in each model. It puts the text where a subject goes in a relation's prompt ("A baby TEXT is called a") and reads the residual stream at the text's last token, at the model's block in the space. With `rel=auto`, the default, it tries all 16 prompts and keeps the one whose nearest known subject is closest, averaged over the models. The point is carried into the space and compared by cosine with the known subjects.

- **Things the facts don't list land in sensible places.** "hedgehog" goes to baby animals in all four models. Its nearest subjects are hare, otter, kangaroo, koala, beaver and rabbit, depending on the model. "Lisbon" lands on Portugal (cosine 0.60 in SmolLM2-135M). With SmolLM2-135M's key for Lisbon swapped into "The official language of France is", the model says "Portuguese" (26% against 0% unswapped).
- **The models agree about as much as they do on known subjects.** For hedgehog, the six pairwise cosines are 0.40–0.58, against the 0.54 median for a known subject. Known subjects typed in their own prompt reach 0.82–0.92 (France). For "Big Ben", Qwen and SmolLM2-360M agree at 0.93, while DeepSeek sits at 0.28–0.41 from the others.
- **A word with no prompt around it is out of distribution.** "France" alone gives cosines of −0.23 to 0.15 between models, and neighbours that are noise (the Phillies, Beloved, "everything"). Every key in the space was read mid-sentence, after a space, at a subject position.
- **A text with no fitting relation goes nowhere in particular.** "Mozart" picks company_country (founder, book author and the like fit no better), and its neighbours are Spotify, Bayer and Sony at cosine 0.3–0.4.

### Pictures, through CLIP

`:canon picture PATH` (and **Picture…** in the playground) places a picture. The models read only text, so a picture goes through CLIP ViT-B/32 (`openai/clip-vit-base-patch32`, read from the Hugging Face cache, `src/vision.rs`). `examples/canonical_pictures.rs` fits the map from CLIP into the space. No picture of any known subject is used to fit it: each known subject's name, as CLIP text ("a photo of giraffe."), is paired with that subject's point in the space. There are two routes:

- **Linear.** Ridge regression from CLIP text to the space, plus a shift for CLIP's modality gap (the mean image embedding minus the mean text embedding). On held-out subjects' names it is good: the nearest known subject is the right one 84.6% of the time (top 5: 97.8%, among 1174; ridge penalty picked on the validation split). On pictures it is poor.
- **Kernel** (the saved route). The picture's CLIP similarity to every known subject's name, through a softmax (sharpness τ 100), weights those subjects' points. A picture can therefore only land among the known subjects, or between them.

The test pictures are 239 COCO 2014 test images whose captions name exactly one of 14 animals in the baby-animal facts. Is the nearest of the 40 baby-animal subjects the pictured animal (chance 2.5%)? Is it the nearest of all 1174 subjects, or in the top 5?

| Route | Right animal | All, first | All, top 5 |
|---|---|---|---|
| CLIP alone, choosing among the names (the ceiling) | 90.0% | 56.1% | 77.8% |
| linear map, with the gap shift | 32.2% | 5.0% | 14.6% |
| linear map, no gap shift | 0% | 0% | 0% |
| linear map, fitted without the animal subjects | 20.9% | 3.8% | 9.2% |
| kernel, τ 50 | 59.0% | 19.7% | 23.4% |
| **kernel, τ 100 (saved)** | **75.7%** | **51.9%** | **55.6%** |
| kernel, τ 200 | 70.3% | 55.6% | 60.7% |
| kernel, τ 400 | 63.2% | 56.1% | 58.6% |
| kernel τ 100, fitted without the animal subjects | 24.3% | 2.5% | 2.5% |

End to end, the picture's point is carried into a model as a key and swapped into "A baby dog is called a" ("cat" for pictures of dogs). Does the model name the pictured animal's young?

| Model | No swap | Its own key for the name | The space's point for the name | Picture, linear | Picture, kernel |
|---|---|---|---|---|---|
| Qwen3-0.6B | 0% | 31.4% | 31.4% | 0% | 3.8% |
| SmolLM2-360M | 0% | 87.0% | 99.2% | 0.8% | 30.1% |

In the playground, a COCO giraffe picture lands on giraffe (cosine 1.00, then zebra and elephant at 0.75). Swapped into SmolLM2-360M's prompt, it makes the model say "calf" 58% of the time, against 0.0% unswapped.

What this does and doesn't show:

- **The space is not the bottleneck.** The space's own point for an animal works as well as, or better than, the model's own key. The loss is in getting from a picture to that point.
- **Pictures don't land in new places.** The kernel blends the points of the subjects whose names look like the picture. A picture of something no fact names has nowhere of its own to go; without the animal subjects, the right animal drops to 24%.
- **The linear map doesn't cross CLIP's modality gap.** It is fitted on text alone. Shifting by the gap helps, from 0% to 32%, but not enough.
- **It needs paired data to do better.** Pictures of the known subjects, paired with their points, could fit a map directly from image to space. That would need on the order of ten images for each of the 1174 subjects, and it hasn't been tried.
- **In the browser too.** Pictures need only CLIP's image tower (88M of its 151M parameters), because the picture map keeps the names already embedded. In f16 that is 176 MB, fetched on the first picture. Its embeddings match full f32 CLIP's (cosine above 0.999, `tests/atlas.rs`). In the browser, the first picture took 3 s, including fetching and building CLIP from a local server, and each one after took 0.8 s, including the two swapped-key answers. There the running model is SmolLM2-135M: the giraffe lands on giraffe, and swapped in, the model writes "giraffe" where SmolLM2-360M wrote "calf" (p(calf) 5.7% against 0.2% unswapped).

```bash
python3 -I examples/pictures/prep_coco.py . out/pictures/coco   # needs nlphuji/mscoco_2014_5k_test_image_text_retrieval in the HF cache
cargo run --release --features metal --example canonical_pictures
```

### Clusters, samples and moving points

`src/clusters.rs` groups the 1174 known subjects with spherical k-means (cosine about the points' centre, the measure the nearest subjects use; k-means++ starts, the best of 8). The clusters are numbered by size and labelled by their commonest relation and two most central subjects. Each cluster also gets a Gaussian in the full 256 dimensions: its members' mean, their top 8 principal directions with each one's spread, and one spread for every other direction. Its *spread* is the root-mean-square distance of its members from their mean, and distances below are in those units.

In the REPL (`src/repl/explore.rs`), and behind the panel:

- `:canon clusters [K]` fits and lists them.
- `:canon sample C[~D] [n=N] [t=T] [temp=X] [rel=R] [models=..]` draws N points from cluster C (or mixes C and D at t), carries each into every model with the space's inverse map, and swaps it into a prompt of the cluster's commonest relation. The prompt's own subject is chosen outside the cluster. An answer counts when it names, as whole words, the answer of a known subject of that relation that isn't the prompt's own; its class is that subject's cluster.
- `:canon point SUBJECT|REL/SUBJECT|#C|input|sampleN` picks up a point. `:canon move X Y [Z]` puts it at those map coordinates, `:canon nudge toward=C [step=F] | axis=1|2|3 [step=F] | noise=S [from=start] | back` moves it in the full space (noise in units of its cluster's spread), and `:canon walk to=C [steps=N]` goes straight to cluster C's centre and reports where the answer first leaves its starting class.
- A move on the map changes only the map's three coordinates. The map's axes are orthonormal, so moving to (x, y) adds a combination of the two axes and leaves the other 254 directions as they were. Two points that look close on the map can still be far apart, and the panel says so.

The clusters at k 12 (mean cosine to their centre 0.62):

| # | Subjects | Relations | Most central |
|---|---|---|---|
| 1 | 191 | antonym 52%, french word 46% | full, new, to eat, day |
| 2 | 164 | capital 59%, language 22%, currency 19% | Mozambique, Morocco, Nicaragua, Cambodia |
| 3 | 130 | company country 63%, founder 36% | Toshiba, Panasonic, Nvidia, Nissan |
| 4 | 113 | capital 39%, currency 31%, language 30% | Poland, Hungary, Croatia, Ukraine |
| 5 | 108 | city country 100% | Seville, Guangzhou, Isfahan, Nagoya |
| 6 | 76 | animal young 53%, inventor 37%, french word 11% | horse, pigeon, fish, rabbit |
| 7 | 73 | book author 100% | Of Mice and Men, Jane Eyre, The Metamorphosis, The Count of Monte Cristo |
| 8 | 70 | landmark country 96% | the Sydney Opera House, the Shwedagon Pagoda, the Golden Temple, the Space Needle |
| 9 | 66 | team city 100% | Raiders, Bruins, Bulls, Buccaneers |
| 10 | 65 | state capital 77%, city country 17%, capital 3% | North Carolina, Minnesota, Wisconsin, Michigan |
| 11 | 62 | element symbol 100% | zirconium, cobalt, chromium, vanadium |
| 12 | 56 | athlete sport 98% | Mario Lemieux, Rory McIlroy, Sidney Crosby, Maria Sharapova |

The countries split in two: Europe (4) and the rest of the world (2), each with its capitals, languages and currencies. A relation that sits wholly in one cluster can't tell whether a sample decodes as its class, since any subject of the relation is in it; clusters 2 and 4 can.

`examples/canonical_clusters.rs` measures them on each model, the model reading its own points: 20 samples from each cluster, then, from 8 known subjects that each model gets right, a walk to another cluster's centre and random moves of 0.5 to 3 spreads.

**Samples decode as their class.** Each cell is how often the model named a known subject of the relation other than the prompt's own (out of 20), then how many of those were in the cluster sampled. Chance is the cluster's share of the relation's subjects:

| # | Relation | qwen06 | smol360 | smol135 | ds15 | Chance |
|---|---|---|---|---|---|---|
| 1 | antonym | 15% / 100% | 15% / 100% | 30% / 100% | 35% / 100% | 100% |
| 2 | capital | 20% / 100% | 60% / 92% | 5% / 100% | 0% / – | 68% |
| 3 | company country | 10% / 100% | 30% / 100% | 30% / 100% | 5% / 100% | 100% |
| 4 | capital | 70% / 100% | 65% / 100% | 0% / – | 0% / – | 31% |
| 5 | city country | 45% / 100% | 85% / 94% | 100% / 95% | 85% / 100% | 91% |
| 6 | animal young | 0% / – | 45% / 100% | 55% / 100% | 15% / 100% | 100% |
| 7 | book author | 15% / 100% | 55% / 100% | 40% / 100% | 10% / 100% | 97% |
| 8 | landmark country | 40% / 100% | 90% / 100% | 70% / 100% | 80% / 100% | 98% |
| 9 | team city | 90% / 100% | 100% / 100% | 100% / 100% | 80% / 100% | 97% |
| 10 | state capital | 0% / – | 25% / 100% | 0% / – | 0% / – | 100% |
| 11 | element symbol | 75% / 100% | 85% / 100% | 35% / 100% | 55% / 100% | 100% |
| 12 | athlete sport | 100% / 100% | 95% / 100% | 100% / 100% | 45% / 100% | 100% |

Where chance is below 100%, the samples mostly stay in their class. From the European cluster, Qwen and SmolLM2-360M named a capital 70% and 65% of the time, every one of them European, against 31% by chance. From cluster 2, SmolLM2-360M's capitals were 92% from cluster 2, against 68%. The smaller models often name nothing: SmolLM2-135M and DeepSeek never named a capital from either country cluster, and a sample of US states only ever drew one from SmolLM2-360M.

**A directed move flips the answer before a random one does.** The walks start from 8 subjects whose own point gives an answer of their own cluster, and go straight to the other cluster's centre, about 1.0–1.2 spreads away for the two country clusters:

| Walk | Model | Answer leaves its class | at (median, spreads) | Names the target cluster |
|---|---|---|---|---|
| Europe → 2 | Qwen3-0.6B | 8/8 | 0.8 | 1/8 |
| Europe → 2 | SmolLM2-360M | 8/8 | 0.7 | 8/8, at 0.7 |
| Europe → 2 | SmolLM2-135M | 8/8 | 0.6 | 0/8 |
| 2 → Europe | Qwen3-0.6B | 8/8 | 0.7 | 4/8, at 0.9 |
| 2 → Europe | SmolLM2-360M | 8/8 | 0.8 | 8/8, at 0.9 |
| 2 → Europe | SmolLM2-135M | 8/8 | 0.4 | 0/8 |
| elements → books | Qwen3-0.6B | 8/8 | 0.8 | (another relation) |
| elements → books | SmolLM2-360M | 2/8 | 1.1 | |
| elements → books | SmolLM2-135M | 8/8 | 1.1 | |
| elements → books | DeepSeek-R1-1.5B | 8/8 | 0.9 | |

Leaving the class usually means the model stops naming any known subject ("located in the capital city of…") rather than naming one of the other cluster. SmolLM2-360M is the exception: in all 16 country walks it ends up naming a capital of the other cluster (France's point gives Paris until 0.9 of the way, then Khartoum). In the playground, Qwen's France gives Paris for 60% of the way to cluster 2, then Rabat. DeepSeek gave no starting capital an answer in its own cluster, so it has no country walks.

Moved the same subjects' points a random direction instead, the answer left its class this often (of 8 subjects, at 0.5 / 1 / 1.5 / 2 / 3 spreads):

| Start | Qwen3-0.6B | SmolLM2-360M | SmolLM2-135M | DeepSeek-R1-1.5B |
|---|---|---|---|---|
| Europe | 0, 1, 2, 1, 5 | 0, 1, 1, 0, 4 | 2, 4, 5, 6, 7 | – |
| cluster 2 | 5, 6, 5, 7, 8 | 0, 1, 4, 7, 5 | 2, 4, 7, 7, 7 | – |
| elements | 1, 2, 1, 4, 5 | 0, 2, 2, 4, 3 | 2, 5, 3, 3, 6 | 2, 3, 3, 2, 2 |

Qwen and SmolLM2-360M keep a European capital through random moves of 1–2 spreads, but lose it 0.7–0.8 spreads toward cluster 2. The directions between clusters matter more than distance. Qwen's cluster 2 capitals are fragile in any direction (5 of 8 change at half a spread).

**One point, every model.** A sample is made in the canonical space and reaches each model by that model's own map: z = μ + Rᵀ(c − offset)/s (undo the translation, rotate back, undo the scale, add the model's mean key). With `models=all`, `:canon sample` puts the same points into all four models through one prompt that each of them reads, and compares what they name. Over 20 samples from each of the 12 clusters (`--agree`), where two models both named a known subject they named the same one 28–38% of the time. With the samples shuffled (one model's answer on one point against the other's on another), it was 2–6%:

| | SmolLM2-360M | SmolLM2-135M | DeepSeek-R1-1.5B |
|---|---|---|---|
| Qwen3-0.6B | 25/83 (shuffled 2%) | 24/63 (6%) | 16/48 (3%) |
| SmolLM2-360M | | 26/94 (3%) | 24/69 (5%) |
| SmolLM2-135M | | | 19/65 (4%) |

Cities agree most (Qwen and SmolLM2-360M named the same country for 6 of 9 points), and athletes, whose answers are few sports, have the highest shuffled rate. The space carries a subject, not just a class. The map R covers 256 of each model's 576–1536 dimensions, so a generated point varies only there; every other direction sits at the model's mean key.

```bash
cargo run --release --features metal --example canonical_clusters -- --n 20
cargo run --release --features metal --example canonical_clusters -- --n 20 --agree   # the same points in all four models
```

### Spellings: the same characters as different tokens

A tokenizer writes " Chile" as one token, but the model takes any sequence of ids, and many spell the same bytes. `src/encodings.rs` counts them all by dynamic programming over the text's bytes. The number of ways to write bytes i onward is the sum, over the tokens that match at i, of the ways to write what follows. `:ways TEXT` lists the count by number of tokens and draws a few uniformly. In Qwen3's vocabulary, " Chile" can be written 27 ways and "Hello, world!" 336. "The Count of Monte Cristo" has 845,680 ways; most use 15 tokens, and three different 6-token ways tie for fewest, one of them the tokenizer's own.

`:canon spell SUBJECT` (and **Spellings** in the playground) reads a known subject's key in its relation's prompt with the name written several ways: the tokenizer's own, two halves, letter by letter, and three drawn uniformly from every spelling. For each one it reports how close the key lands to the own spelling's point, the nearest known subject, the answer with the whole prompt written that way, and the answer with the key swapped into another subject's prompt.

The models read only their own spelling. Written as one token, " Chile" in "The capital of Chile is" gives Santiago 44% (Qwen), 91% (SmolLM2-360M) and 60% (SmolLM2-135M). Written " Chi|le", Qwen still gives 10.6% and the others 0.1–0.3%; letter by letter, all of them give 0%. The key moves just as far. Other spellings land at cosine 0.1–0.5 from the own spelling's point, often nearer Eritrea or Kylian Mbappé than Chile. Swapped into "The capital of France is", the own spelling's key gives Santiago 70–78% in every model, and every other spelling's key gives 0–1%. Over every 12th known subject (`examples/canonical_spellings.rs`):

| Spelling | Model | Cosine to own | Nearest subject still it | p(answer), prompt written so | p(answer), key swapped |
|---|---|---|---|---|---|
| own | Qwen3-0.6B / SmolLM2-360M / SmolLM2-135M / DeepSeek | 1 | 100% | 18% / 48% / 27% / 12% | 18% / 43% / 24% / 9% |
| two halves | | 0.54 / 0.59 / 0.43 / 0.60 | 74% / 76% / 51% / 80% | 5.6% / 20% / 6.0% / 4.1% | 5.4% / 16% / 5.2% / 3.9% |
| 3 drawn uniformly | | 0.43 / 0.33 / 0.23 / 0.45 | 50% / 40% / 20% / 55% | 1.6% / 6.7% / 1.9% / 3.3% | 2.1% / 6.0% / 2.3% / 2.1% |
| letter by letter | | 0.33 / 0.18 / 0.09 / 0.31 | 36% / 18% / 5% / 33% | 1.3% / 1.9% / 0.7% / 1.3% | 1.5% / 1.9% / 1.1% / 1.6% |

A name can be written a median of 75–88 ways (up to 270,000). The key still points near the right subject for most two-piece spellings, but the model has lost most of the fact: the answer keeps a fifth to two fifths of its probability, and close to nothing for spellings a vocabulary would produce at random. What a model knows about a name is filed under its usual tokens, and the canonical space, fitted on those keys, inherits that.

### Many paths at once: summed answer probability

Greedy decoding gives one reply and hides how much the model believed it; sampling hotter finds more, but a hot sample's frequency is not the model's probability. `src/branch.rs` grows many continuations as one tree. Branches fork the cached prefix (a cloned `KvCache` shares the prefix's tensors), so a shared prefix runs once. Every path keeps log p (temperature 1) and log q (what the search used), so it can be weighted back to p. There are three ways to grow the tree:

- **sample**: n draws at temperature T, merged where they pick the same token, each weighted by p/q and normalised (self-normalised importance sampling).
- **beam**: stochastic beam search, Gumbel-top-k (Kool, van Hoof and Welling 2019). It gives k distinct sequences drawn without replacement from the tempered model, each weighted by p over its chance of being drawn, 1 − exp(−exp(φ − κ)), where κ is the (k+1)-th largest perturbed score.
- **entropy**: the likeliest token while the next-token entropy is below h nats, and up to `width` branches (each at least 2%) where it is above, with at most `leaves` paths.

`branch::group` sums the leaves by the answer they come to. Its **share** is the summed weight, an estimate of that answer's probability over all its phrasings. Its **p** is the summed probability of the distinct paths found, a lower bound. Tests on a made-up model whose distribution can be enumerated check four things: full branching finds every path with total mass 1; Gumbel-top-k returns k distinct paths, and its averaged shares match the exact answer probabilities; p/q weighting of T=3 draws recovers p where the raw hot frequencies don't; and on a real model, each path's log p equals `align::continuation_logprobs`.

`:branch [beam|sample|entropy] [k=8] [n=32] [t=1] [h=1] [len=12] [TEXT]` runs it on copies of the context (TEXT is continued after it, and the context is left as it was), and **Branches** in the playground draws the tree. Edges are as thick as the path's probability so far, branch points are as large as the entropy there, and leaves join their answer with a line as thick as their weight. On "The capital of Australia is", Qwen3-0.6B's beam (k=8) gives Sydney 62% and Canberra 36% (two phrasings), from 34 one-token forward passes. In the browser, SmolLM2-135M's entropy tree for France (16 paths, 74 forward passes) takes about a second.

**Does summing over phrasings recover dark memories?** Barely. `examples/branch_recall.rs` reruns the dark-memory and canonical-swap evaluations with Qwen3-0.6B as the recipient and SmolLM2-360M as the donor. A tree counts a fact as recalled when y's answer has the largest share. A path's answer is the earliest of the relation's answers named as a whole word in its first sentence, so " located in Minsk" names Minsk. The trees are: beam k=8 at T=1; sample n=16 at T=1; hot n=16 at T=1.5, weighted p/q; entropy h=1 nat, 3 branches of at least 2%, 16 paths; up to 12 tokens each. In parentheses is the lenient count: y's answer has the largest share among the paths that name some answer of the relation, a forced choice like rank-1 but over what the model writes.

| Swap (Qwen3-0.6B recipient) | n | greedy | greedy, same judge | rank-1 | beam | sample | hot | entropy |
|---|---|---|---|---|---|---|---|---|
| dark memories, SmolLM2-360M's rotated key | 65 | 3 | 4 | 26 | 3 (5) | 5 (7) | 1 (5) | 4 (9) |
| the same, no swap (x's prompt) | 65 | 0 | 0 | 8 | 1 (3) | 0 (1) | 1 (1) | 1 (1) |
| the same, no swap, y's own prompt | 65 | 0 | 12 | 54 | 12 (17) | 12 (23) | 4 (12) | 21 (34) |
| canonical swaps, SmolLM2-360M's key through the space | 105 | 54 | 55 | 72 | 55 (60) | 58 (64) | 32 (39) | 62 (63) |
| the same, Qwen's own key (self-swap) | 105 | 90 | 91 | 100 | 86 (93) | 89 (94) | 55 (66) | 94 (97) |

The summed answer probability recovers 1–5 of the 65 dark memories (up to 9 leniently). Greedy recovers 3 and rank-1 recovers 26. Of the 26 that rank-1 finds, the entropy tree puts y's answer first in 4. For 18 of them it puts most weight on a reply that names no answer of the relation (" the capital…", " located…", "…?"), and the median share of y's answer is 0. The trees find little of the distribution there: the entropy tree's paths hold a median p of 0.05. So the rotated key raises the answer's rank among the candidates without making the model say it. Where the fact is plainly in the model, summing helps. On y's own prompt the entropy tree gets 21 where greedy gets 12. On the canonical swaps it gets 62 of 105 against greedy's 54, still under rank-1's 72. Hot sampling is the worst of the four. With 16 draws at T=1.5, the p/q weights fall on a few paths, and their variance outweighs the extra paths it finds. An earlier run that ended a path as soon as it could no longer start with an answer, the way greedy recall is judged, cut off exactly those phrasings: 0–2 dark memories, and 60 canonical swaps for the entropy tree. Per item, the trees ran 33–115 one-token forward passes (beam fewest, hot most) on top of one prompt pass.

Not done yet: base models (the post's Qwen2.5-1.5B/7B/14B, Llama-3.2-3B, Llama-3.1-8B, Mistral-7B, Falcon3-7B and DeepSeek-7B are all llama/qwen2 and run on this decoder; Gemma, GLM and Granite don't), the MLP baseline, the whitened and Wasserstein variants, and the paraphrase check for dark memories. The runs check free memory before each model and as they go, and stop below `--min-free` (default 30%).

## Examples

```sh
cargo run --release --features metal --example sad_direction   # learn-mech-interp 03-steering/01-02, plus a mid-stream switch
cargo run --release --features metal --example live_edit       # edits after every token, an attention-sink hook, a logit ban
cargo run --release --features metal --example refusal         # the refusal direction: pick the block, ablate, add, save
cargo run --release --features metal --example censorship      # official-line rates, the censorship and candor directions
cargo run --release --features metal --example devolve         # how fast deleted stops lead to loops, under each steering
cargo run --release --features metal --example handoff         # does a conversation carried to another model change how it ends?
cargo run --release --features metal --example platos_key      # Plato's Key: rotate one model's subject keys into another's
cargo run --release --features accelerate --example platos_more # its follow-ups: top-k compression, ridge, chaining, dark memories
cargo run --release --features accelerate --example platos_canonical # one canonical key space for every model, against direct
cargo run --release --features metal --example canonical_pictures # pictures into that space through CLIP, measured on COCO
cargo run --release --example clip_vision -- out/platos/canonical/256/clip_vision.safetensors   # CLIP's image tower alone in f16, for the browser
cargo run --release --features metal --example canonical_clusters # clusters of that space: samples, walks and noise, per model
cargo run --release --features metal --example canonical_spellings # the same names written as other tokens: same point? same answer?
cargo run --release --features accelerate --example branch_recall # dark memories and canonical swaps, judged by summed answer probability
```

From one run of `sad_direction` with 8 hand-written pairs: the plain reply is "A dog is a loyal companion who always follows its owner around…". With a 2× push at `resid.11` it becomes "A dog is a creature of shadows, often left behind by the world." In the mid-stream demo the push is switched off after 12 tokens, that text is deleted and the cache recomputed, and the model goes back to "A dog is a loyal and affectionate companion…".

## Tests

`cargo test --features metal` (or without the feature on other machines) checks the surgery on tiny random-weight llama, qwen2 and qwen3 models. Each exact edit must match a fresh run. Spliced edits must leave layer-0 keys and values identical to a fresh run (that tests the re-rotation). Hiding must equal deleting with gaps, a neuron push must equal adding its `down_proj` column, and clearing steering then recomputing must leave no trace. `tests/thinking.rs` checks that the thinking cap forces the closing phrase at exactly `max` tokens, that the floor nudges instead of closing, and that a reply never ends inside an open think block; `tests/selfchat.rs` covers each chat template, DeepSeek's included. `tests/align.rs` checks answer judging, that Procrustes recovers a planted rotation and scale (square and non-square), that chained maps compose, that the top-k rotation recovers a map inside a subspace, that ridge recovers a linear map and its rescaling restores the spread, that continuation log-probabilities match one-token-at-a-time runs, and that a swapped key reaches the next blocks. `tests/canonical.rs` checks that the canonical space recovers planted rotations when each view misses different facts, that two views reduce to pairwise Procrustes, that a saved space loads back, and that the playground's swap trials leave the reply unchanged when the key put back is the model's own, and change it when the key is a different one. `tests/atlas.rs` checks that the atlas places planted facts so each one is its own nearest and the models agree, that it loads back unchanged (it was once saved transposed), that a key read from the prefix alone equals the key at the subject token of the whole prompt, `:canon embed` through the REPL on a space loaded the way the browser loads it, the picture map's two routes and their save and load, CLIP's resize, crop and normalisation, `:canon picture` from an upload with a tiny made-up CLIP handed over the way the browser does it, and (when CLIP is in the Hugging Face cache) that the f16 image tower gives full CLIP's embedding. It also runs `:canon clusters`, `sample`, `point`, `move`, `nudge` and `walk` through the REPL on the tiny model's space. It also runs `:canon spell` and `:ways`. `tests/encodings.rs` checks the count of every spelling against hand counts (and Fibonacci for a run of letters with every pair a token), that special tokens spell nothing, and that draws are uniform and spell the text. `tests/clusters.rs` checks that k-means recovers planted groups the same way every time, that samples have their cluster's mean and spread and land in it, and that a move on the map changes nothing off it. `tests/branch.rs` checks the branching sampler on a made-up model whose paths can be enumerated: full branching finds every path and all the probability, a beam with room for everything is exact, Gumbel-top-k draws distinct paths whose weighted shares average to the exact answer probabilities, p/q weights undo a hot temperature, entropy branching splits only where the model is unsure, paths on a real model carry their own `continuation_logprobs`, and `:branch` through the REPL leaves the context as it was. `tests/stops.rs` checks the repeat finder, that p(stop) follows the stop logit, that deleted stops are resampled and counted down, that running ahead predicts the next `:gen` and changes nothing, and that the loop guard marks, stops and rewinds.

## Limits

- One sequence at a time (batch size 1).
- The cache grows with `Tensor::cat`, so each decode step copies the cache. Fine for a few thousand tokens; a preallocated buffer would be faster.
- With bf16 (the GPU default), re-rotated keys pick up a little rounding error with every move. Use `--dtype f32` when you need splices to be exact.
- Not implemented: mistral's sliding window, YaRN/dynamic RoPE scaling, weight-level abliteration, and architectures outside the Llama family (Gemma, Phi, GPT-2).

## License

Copyright 2026 Carter Cole. Licensed under the [Apache License, Version 2.0](LICENSE). That covers the code and the hand-written data in `data/`. The models it runs are not included: their weights come from Hugging Face under each model's own licence, on its model page (Qwen3-0.6B and SmolLM2, the defaults here, are Apache-2.0; some others in `:models`, such as Llama 3.2, have their own terms).
