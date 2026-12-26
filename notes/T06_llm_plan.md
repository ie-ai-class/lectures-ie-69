---
nav_exclude: true
---

# T06 LLM: Detailed Topic Plan

Status: all six sessions drafted for review (S1 `_text_to_vectors`, S2 `_self_attention`, S3 `_qkv_multihead`, S4 `_gpt_model`, S5 `_pretraining`, S6 `_finetuning`); not yet compiled. Each session becomes `src/T06_llm/S<k>/_<name>.tex`, like T04/T05.

## Decisions so far

- 6 sessions over about 4 weeks (12 hours), so roughly 2 hours per session.
- Style: bullets first, like `src/T04_cnn/S1/_motivation.tex`. **Hand calculation first, then code.** Students only need to _recognise_ the code (a commented `codebox`), not explain it line by line.
- **Decoder-only (GPT) focus.** The encoder and BERT appear only in an aside box (S4).
- Running IE example: **demand forecasting**, continued from T05.
- Overlap with T05 S5: S2 opens with a short "recall Section 5.5" box (encoder–decoder attention), then goes straight to what is new in _self_-attention.
- Our own small numbers for exercises, inspired by the book but not copied from it.

## Sources

- Raschka, _Build a Large Language Model (From Scratch)_, in `notes/_no_commit/` (not committed). The spine of the chapter:
  - Ch 1: overview → S1 intro
  - Ch 2: text data → S1
  - Ch 3: attention → S2, S3
  - Ch 4: GPT model → S4
  - Ch 5: pretraining → S5
  - Ch 6–7: fine-tuning → S6
  - App E: LoRA → S6
- Algorithm Whiteboard (Rasa) videos; transcripts are in `notes/_no_commit/algorithm_whiteboard_0*.txt`:
  1. _Self Attention_: reweighting a noisy time series, the limits of proximity in language ("Noah … she … cat"), dot-product similarity ("bank of the river"), no weights, order-free. → S2
  2. _Keys, Values, Queries_: scores → normalise → weighted sum; add trainable K/Q/V matrices; the database analogy; redrawn as linear layers. → S3
  3. _Multi-Head Attention_: "I gave my dog Charlie some food" (who, to whom, what); parallel heads; concatenate, then a dense layer; the tensor2tensor visualisation. → S3
  4. _Transformers_: scaled dot product, optional masking, the encoder block (add & norm, feed-forward, ×N), residuals against vanishing gradients, positional encoding (learned or fixed), RNN vs. attention (parallelism, gradient path). → S4 (and S1 for position)
- Interactive visualisations (use them as `notebox` "Try it" links, and in class as live demos):
  - **Transformer Explainer** (Polo Club, Georgia Tech), https://poloclub.github.io/transformer-explainer/ : GPT-2 small running in the browser. Type a prompt and step through the embeddings, Q/K/V, the attention matrix, the MLP and the output probabilities, with temperature and top-k sliders. → S2–S5
  - **LLM Visualization** (Brendan Bycroft), https://bbycroft.net/llm : a 3-D walkthrough of every operation in a tiny GPT (nano-gpt), with GPT-2 and GPT-3 at scale for comparison. → S4 (also S1 embeddings)
  - **exBERT** (Hugging Face Space), https://huggingface.co/spaces/exbert-project/exbert : inspect the attention of each layer and head in BERT / GPT-2 for your own sentence. → S3 (multi-head), S4 (encoder aside)
- Previous lecture `src/_backup/llm/S1/_llm_overview.tex`: history, scaling, "from text predictor to assistant" (RLHF). → S5/S6 context.

All numbers below were computed and checked (rounded to 3 d.p.).

---

## S1 From Text to Vectors (`S1/_text_to_vectors.tex`, book Ch 1–2)

### 1.1 What an LLM is (short intro)

- Recall T05: next-token prediction, softmax over the vocabulary, sampling.
- The three stages from the book: **pretraining → fine-tuning → use**.
- The roadmap of the chapter: data → attention → GPT block → pretraining → fine-tuning.

### 1.2 Tokenizing

- Word-level: the vocabulary is huge and unknown words break it. Character-level (T05): long sequences.
- **Byte pair encoding (BPE)**: start from characters and repeatedly merge the most frequent adjacent pair.
- **Ex 1 (BPE by hand):** word counts hug×10, pug×5, pun×12, bun×4, hugs×5.
  - Merge 1: `u g` (count 20) → hug = h·ug, pug = p·ug, hugs = h·ug·s
  - Merge 2: `u n` (16) → pun = p·un, bun = b·un
  - Merge 3: `h ug` (15) → hug, hugs = hug·s
  - (No ties at any step; verified.)
- GPT-2 vocabulary: 50,257 tokens. Special token `<|endoftext|>` separates documents.
- `notebox`: try https://tiktokenizer.vercel.app (English vs. Thai token counts).

### 1.3 Token IDs and training pairs

- Text → token IDs (integers).
- **Sliding window**: the input is a chunk of $T$ IDs and the target is the same chunk shifted by one.
- **Ex 2:** IDs (40, 367, 2885, 1464, 1807, 3619), context 4, stride 1 → write the input/target rows; count how many next-token predictions one row gives (4).
- Link to T05 S2: the same as the "hello" pairs, but all positions are trained at once.

### 1.4 Token embeddings and position embeddings

- An embedding table of $V \times d$ (a lookup, T05 S2).
- **Ex 3:** GPT-2 small, $d = 768$: token table $50{,}257 \times 768 = 38{,}597{,}376$; position table $1024 \times 768 = 786{,}432$.
- Attention ignores order (Video 1/4), so a **position embedding** is added: $\mathbf{x}_i = \text{tok}_i + \text{pos}_i$.
- **Ex 4:** "dog bites man" vs. "man bites dog": the same token vectors, but different sums once positions are added (2-D numbers).
- GPT-2 _learns_ its position table; the original Transformer used fixed sine/cosine (aside).

### 1.5 Try it

- LLM Visualization (bbycroft): the first steps, token and position embedding tables, shown as a lookup.

### 1.6 Code (recognise only)

- `tiktoken` encode/decode; a sliding-window `Dataset`; `nn.Embedding` for tokens and positions.

---

## S2 Self-Attention Without Weights (`S2/_self_attention.tex`, Video 1, book 3.1–3.3)

### 2.0 Recall box (T05 S5)

- Encoder–decoder attention: a decoder query scores encoder states → softmax → weighted average.
- New today: **self**-attention. Every token of one sequence is the query in turn, attending to the same sequence.

### 2.1 Attention as reweighting (Video 1, demand version)

- Smooth a noisy demand series by replacing each week with a weighted average of nearby weeks.
- **Ex 1:** demand (…, 30, 22, 28, …), weights (0.25, 0.5, 0.25) around week $i$ → $0.25\cdot30 + 0.5\cdot22 + 0.25\cdot28 = 25.5$.
- The weights sum to 1 and depend only on **distance**, like exponential smoothing (T05 S1).

### 2.2 Proximity is wrong for language

- Video 1: "Noah can be annoying, but she is a great cat." _She_ should look at _Noah_ and _cat_, which are not the nearest words.
- We want weights based on **meaning**, i.e. on the embeddings.

### 2.3 Similarity = dot product

- Embeddings of related words point in similar directions (T05 / `_llm_overview`).
- Score $e_{ij} = \mathbf{x}_i^\top \mathbf{x}_j$ → weights $\alpha_{ij} = \text{softmax}_j(e_{ij})$ → context $\mathbf{z}_i = \sum_j \alpha_{ij}\mathbf{x}_j$.

### 2.4 Ex 2: "bank of river" by hand

- Embeddings: bank $= (1, 1)$, of $= (0.2, 0.2)$, river $= (0, 2)$.
- Query _bank_: scores $(2, 0.4, 2)$ → weights $(0.454, 0.092, 0.454)$ → $\mathbf{z} = (0.472, 1.381)$. _Bank_ moves towards _river_.
- Query _river_: scores $(2, 0.4, 4)$ → $(0.116, 0.024, 0.860)$ → $\mathbf{z} = (0.121, 1.841)$.
- Query _of_: scores $(0.4, 0.08, 0.4)$ → $(0.367, 0.266, 0.367)$ → $(0.420, 1.154)$.
- Fill the full $3 \times 3$ weight matrix (each row sums to 1); it is drawn as a heat map.

### 2.5 Matrix form

- $\mathbf{E} = \mathbf{X}\mathbf{X}^\top$, $\mathbf{A} = \text{softmax}_{\text{rows}}(\mathbf{E})$, $\mathbf{Z} = \mathbf{A}\mathbf{X}$. The output has the same shape as the input.

### 2.6 What this simple version cannot do (Video 1 ending)

- No trainable parameters, so it cannot learn task-specific relations.
- It ignores order, which is why S1 adds position embeddings.
- It works for any length, and every pair is computed at once (in parallel, unlike an RNN).
- → S3 adds weights.

### 2.7 Try it

- Transformer Explainer: type "the bank of the river" and look at the attention row for _bank_. Compare it with Ex 2. (That model has trained Q/K/V, so this is a preview of S3.)

### 2.8 Code (recognise only)

- `scores = X @ X.T; weights = torch.softmax(scores, dim=-1); Z = weights @ X`

---

## S3 Queries, Keys, Values; Causal and Multi-Head (`S3/_qkv_multihead.tex`, Videos 2–3, book 3.4–3.6)

### 3.1 Three roles, three matrices (Video 2)

- Each $\mathbf{x}$ is used three times: as the one asking (query), as the one being compared (key), and as the content returned (value).
- Database analogy: query → match keys → return values (an imperfect but useful analogy).
- $\mathbf{q} = \mathbf{x}\bW_q$, $\mathbf{k} = \mathbf{x}\bW_k$, $\mathbf{v} = \mathbf{x}\bW_v$: linear layers without bias, all learned.

### 3.2 Scaled dot-product attention

- $\text{Attention}(\mathbf{Q},\mathbf{K},\mathbf{V}) = \text{softmax}(\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k})\,\mathbf{V}$.
- **Ex 1 (why scale):** softmax(8, 0) = (0.9997, 0.0003) vs. softmax(1, 0) = (0.731, 0.269). Large scores make the softmax nearly one-hot, so gradients become tiny (link to saturation in T05 S3).
- **Ex 2 (Q, K, V by hand):** $\mathbf{x}_1 = (1, 0)$, $\mathbf{x}_2 = (0, 1)$; $\bW_q = \text{diag}(1, 2)$, $\bW_k = \mathbf{I}$, $\bW_v = \text{diag}(2, 1)$; $d_k = 2$.
  - $\mathbf{Q} = [(1,0); (0,2)]$, $\mathbf{K} = [(1,0); (0,1)]$, $\mathbf{V} = [(2,0); (0,1)]$
  - Row 1 scores $/\sqrt2$: $(0.707, 0)$ → weights $(0.670, 0.330)$ → $\mathbf{z}_1 = (1.340, 0.330)$
  - Row 2: $(0, 1.414)$ → $(0.196, 0.804)$ → $\mathbf{z}_2 = (0.391, 0.804)$

### 3.3 Causal attention (the GPT part)

- A next-token predictor must not look at future tokens (link to bidirectional RNNs in T05 S5).
- Mask: set the scores above the diagonal to $-\infty$ before the softmax.
- **Ex 3:** a $3\times3$ score matrix. Row 2 scores (1, 2, _masked_) → (0.269, 0.731, 0). Row 1 is always (1, 0, 0). In Ex 2 with the mask, row 1 becomes (1, 0).
- Demand: a forecaster may use only past weeks, so it is causal by nature.
- Dropout on the attention weights: one bullet.

### 3.4 Multi-head attention (Video 3)

- "I gave my dog Charlie some food": _gave_ needs who (I), to whom (Charlie), what (food). One head is overloaded.
- $h$ heads run in parallel with separate $\bW_q, \bW_k, \bW_v$; concatenate, then an output projection back to $d$.
- In practice: $d = 768$, $h = 12$, so each head has $d_k = 64$.
- **Ex 4 (parameters, GPT-2 small):** Q/K/V: $3 \times 768 \times 768 = 1{,}769{,}472$; output projection $768\times768 + 768 = 590{,}592$; total $2{,}360{,}064$. This is independent of the number of heads.
- `notebox` / live demo: **exBERT**. Pick a layer and compare heads on "I gave my dog Charlie some food"; different heads attend to different words (replaces the tensor2tensor demo in Video 3).
- Transformer Explainer: expand the attention step to see Q, K, V, the scaled scores, the causal mask and the softmax for one head.

### 3.5 Code (recognise only)

- A compact `MultiHeadAttention` module with `register_buffer` mask, `masked_fill`, `softmax`, `view`/`transpose` for heads.

---

## S4 The Transformer Block and GPT (`S4/_gpt_model.tex`, Video 4, book Ch 4)

### 4.1 From the paper to GPT

- "Attention Is All You Need" (2017): encoder–decoder for translation.
- **GPT keeps only the decoder stack, with masked self-attention and no cross-attention.**
- Aside box: the encoder (Video 4's focus) has unmasked attention and gives contextual embeddings; this is **BERT**, used for classification and search.
- One bridging figure: paper diagram → encoder block (video) → GPT block.

### 4.2 The block

- $\mathbf{x} \leftarrow \mathbf{x} + \text{MHA}(\text{LN}(\mathbf{x}))$; $\;\mathbf{x} \leftarrow \mathbf{x} + \text{FFN}(\text{LN}(\mathbf{x}))$ (pre-norm, as in GPT-2).
- **LayerNorm** **Ex 1:** $(1, 2, 3, 6)$: mean 3, variance 3.5, std 1.871 → $(-1.069, -0.535, 0, 1.604)$. Before LN vs. after LN.
- **Feed-forward:** $768 \to 3072 \to 768$ with **GELU**. Ex: GELU(1) = 0.841, GELU(−1) = −0.159, GELU(2) = 1.955, compared with ReLU.
- **Residuals** (Video 4's gradient argument): the same idea as ResNet (T04 S4) and the LSTM cell state (T05 S4).
- Attention mixes information **between** tokens; the FFN processes **each** token on its own.

### 4.3 The whole GPT

- Token emb + pos emb → dropout → $N \times$ block → final LN → linear head to $V$ logits.
- **Ex 2 (count GPT-2 small, step by step):**
  - Token emb 38,597,376; pos emb 786,432
  - Per block: attention 2,360,064 + FFN 4,722,432 + 2 LNs 3,072 = **7,085,568**
  - 12 blocks = 85,026,816; final LN 1,536; output head $768 \times 50{,}257 = 38{,}597{,}376$
  - Total **163,009,536**. With **weight tying** (the head reuses the token table): **124,412,160**, the "124M".
- Where the parameters sit: roughly half in the FFNs, and large in the embeddings.

### 4.4 Generating text

- Take the logits at the **last** position → softmax → pick a token → append → repeat (T05 S2 loop).
- Ex: greedy pick from a small logit vector; an untrained model produces gibberish.

### 4.5 RNN vs. Transformer (Video 4 ending; recall T05 S5)

- Parallel over positions; gradient path length 1 between any two tokens; cost $T^2$.
- Demand aside: a causal transformer forecaster can attend directly to "52 weeks ago" (path 1 vs. 52 steps in an RNN; T05 S3 Ex 5). Time-series transformers exist; one bullet.

### 4.6 Try it

- LLM Visualization (bbycroft): follow one token through nano-gpt (embedding → LN → attention → MLP → residual → head), then switch to GPT-2 and GPT-3 to see the scale. Ask students to match each stage to the block equations in 4.2.
- exBERT: the aside on encoders (BERT, unmasked attention vs. GPT, masked).

### 4.7 Code (recognise only)

- The `GPTModel` and `TransformerBlock` classes (short), a parameter-count print, `generate_text_simple`.

---

## S5 Pretraining (`S5/_pretraining.tex`, book Ch 5)

### 5.1 The loss

- Cross-entropy averaged over every position of every row (S1 sliding window).
- **Ex 1:** an untrained model ≈ uniform, so loss $\approx \ln 50{,}257 = 10.825$.
- **Perplexity** $= e^{\text{loss}}$, "how many tokens it is choosing between".
  - **Ex 2:** probabilities of the correct tokens $0.5, 0.25, 0.5, 0.125$ → losses $0.693, 1.386, 0.693, 2.079$ → mean $1.213$ → perplexity $3.364$ ($= 128^{1/4}$).
  - Untrained: perplexity ≈ 50,257 (the vocabulary size).

### 5.2 Training loop

- The same loop as T03/T05: forward, loss, backward, AdamW step.
- Train/validation split of a short story (the book uses "The Verdict"). The curves show overfitting on a tiny text.
- Samples improve over epochs (compare Karpathy in T05 S5).

### 5.3 Decoding strategies

- Temperature (recall T05 S2).
- **Top-k**: keep the $k$ largest logits, set the rest to $-\infty$, then softmax.
  - **Ex 3:** logits (4.0, 3.0, 2.5, 1.0, 0.5), $k = 3$ → exponentials (54.598, 20.086, 12.182) → (0.629, 0.231, 0.140, 0, 0).
- Combine temperature and top-k.

### 5.4 Pretrained weights and the cost of scale

- Loading OpenAI's GPT-2 weights into our model (same architecture).
- Scale: from GPT-2 (2019) to GPT-3 (175B) and beyond; data in tokens; why most people fine-tune instead of pretraining. Use `_llm_overview` scaling content.

### 5.5 Try it

- Transformer Explainer: the same prompt at temperature 0.2, 1 and 2, and with top-k = 1 and 50. Compare with Ex 3.

### 5.6 Code (recognise only)

- `calc_loss_batch`, the training loop, `generate` with temperature and top-k, `torch.save` / `load_state_dict`.

---

## S6 Fine-Tuning (`S6/_finetuning.tex`, book Ch 6–7, App E)

### 6.1 Two kinds of fine-tuning

- **Classification** (spam / not spam) vs. **instruction** (follow a request).

### 6.2 Classification fine-tuning

- Replace the 50,257-way head with a 2-way head.
- Use the **last token**'s output: under causal attention, it is the only token that has seen the whole message.
- **Ex 1:** new head parameters $768 \times 2 + 2 = 1{,}538$.
- Freeze most layers and train the last block plus the head. Report accuracy.
- IE example idea: classify maintenance logs or customer complaints by category.

### 6.3 Instruction fine-tuning

- The Alpaca prompt format: "### Instruction / ### Input / ### Response".
- **Ex 2:** format one example by hand; mark which tokens count in the loss (padding masked with −100).
- Batches: padding and the `<|endoftext|>` token.
- Evaluate with a larger LLM as judge (scored 0–100).

### 6.4 From text predictor to assistant

- From `_llm_overview`: pretraining → instruction tuning → preference tuning (RLHF / DPO), at a bullet level.

### 6.5 LoRA (App E)

- Freeze $\bW$; learn a low-rank update $\bW + \mathbf{A}\mathbf{B}$ with $\mathbf{A}: d\times r$, $\mathbf{B}: r\times d$.
- **Ex 3:** $d = 768$, $r = 8$: full $589{,}824$ vs. LoRA $2\cdot768\cdot8 = 12{,}288$ (2.08%).
- Why it matters: fine-tuning large models on a single GPU.

### 6.6 Closing

- What the chapter built, end to end, mapped onto the stages of the book's figure.

---

## Open items

- Time budget: S3 and S4 are the heaviest. If needed, move the multi-head code or the BERT aside to optional.
- Decide the companion code source: the book's GitHub repository (`rasbt/LLMs-from-scratch`), or our own trimmed snippets.
- Figures to draw: the attention heat map (S2), Q/K/V flow (S3), causal mask grid (S3), GPT architecture (S4), training-loss curve (S5, schematic), LoRA diagram (S6).
