---
nav_exclude: true
---

# T05 RNN: Detailed Topic Plan

Status: all five sessions written — S1 `S1/_motivation.tex`, S2 `S2/_vanilla_rnn.tex`, S3 `S3/_training.tex`, S4 `S4/_lstm_gru.tex`, S5 `S5/_to_llm.tex`. Next: compile and review each, then the open items below.

## Decisions so far

- 5 sessions, mirroring T04 S1–S5. A session may be short.
- Style: bullets first, like `src/T04_cnn/S1/_motivation.tex`. Exercises in `stepbox` with `\sol` blanks. Use `resultbox`, `patternbox` and `notebox` as T04 does.
- Every hand calculation uses a scalar or 2-D hidden state, so students can do it on paper.
- Running IE example: **demand forecasting** (weekly sales of a product).
- Running text example: Karpathy's character model on "hello".
- BPTT: **intuition only** (the gradient is a product of factors). A full hand derivation can come later.
- Goal: the foundation for the LLM story in `src/_backup/llm/S1/_llm_overview.tex`, which covers next-token prediction, embeddings, the RNN, then attention.

## Sources

- Karpathy, _The Unreasonable Effectiveness of RNNs_: task shapes, the char-RNN "hello" example, sampling and temperature, samples during training, interpretable neurons.
- Olah, _Understanding LSTM Networks_: unrolling, long-term dependencies ("clouds … sky" vs. "France … French"), LSTM gate walkthrough, GRU, variants.
- Varty, _Visualizing RNNs_: toy tasks 1,0,1,0 and 1,1,0; vocab 2 / hidden 3 = 26 parameters; hidden-state traces.
- Medium (hasanshujaat4), _RNN and its variants_: it refused automated access (HTTP 403), so I have not read it. Paste its key points here to include them.

All numbers below were computed and checked (rounded to 3 d.p.).

---

## S1 Motivation: Sequences as Data (`S1/_motivation.tex`, short)

### 1.1 Data that comes in order

- Examples: text, speech, stock prices, sensor readings, **weekly demand**.
- In all of these, order carries meaning: shuffle the weeks and the trend is gone.
- Notation: a sequence $x_1, x_2, \dots, x_T$, where the length $T$ can change from sample to sample.

### 1.2 Demand forecasting with an MLP (fixed window)

- Predict next week's demand from the last 4 weeks: 4 inputs → 8 hidden → 1 output.
- **Ex 1 (parameters):** $(4+1)\cdot 8 + (8+1)\cdot 1 = 49$. With a 52-week window: $(52+1)\cdot 8 + 9 = 433$.
- Weaknesses (match the "three weaknesses" pattern in T04 S1):
  1. **Fixed length.** The window size is chosen in advance, and anything older is invisible.
  2. **No sharing across time.** The weight on "week −1" is unrelated to the weight on "week −2", so a pattern learned at one lag is unknown at another (the same as Weakness 3 in T04).
  3. **Parameters grow with the window.**
- Text makes it worse: a 10-token window with a vocabulary of 10,000 gives 100,000 one-hot inputs.

### 1.3 Task shapes (Karpathy / Varty figure)

- one-to-one (an ordinary MLP), one-to-many (image captioning), many-to-one (sentiment; **forecast the next week**), many-to-many synced (tag every frame), many-to-many seq2seq (translation).
- **Ex 2:** match 5 applications to their shapes, including "forecast the next 4 weeks of demand" (seq2seq) and "flag an anomalous day" (synced).

### 1.4 Turning text into numbers

- Vocabulary, tokens, one-hot vectors. A short link to tokens/subwords (the LLM overview, Section 1).
- **Ex 3:** vocab {h, e, l, o}; one-hot encode "hello" as a $4\times5$ matrix.
- Next-token prediction is just classification: softmax + cross-entropy (reuse T03 S6).

### 1.5 The key idea (preview)

- As written: exponential smoothing $h_t=(1-\alpha)h_{t-1}+\alpha x_t$ is used as the bridge (Ex 6: $\alpha=0.5$, $h_0=20$, $x=(30,20,26)$ → 25, 22.5, 24.25). An RNN is the learned, vector, nonlinear version.
- Keep a **memory** vector $\bh_t$, and update it with the same rule at every step.
- One `patternbox`: CNN shares weights across space, an RNN shares them across time.

---

## S2 The Vanilla RNN (`S2/_vanilla_rnn.tex`)

### 2.1 The recurrence

- $\bh_t = \tanh(\bW_h \bh_{t-1} + \bW_x \bx_t + \bb)$, $\;\hat\by_t = \bW_y \bh_t + \bc$.
- Compact "loop" diagram, then the **unrolled** diagram (Olah). The same weights appear in every box.
- $\bh_0 = \mathbf{0}$ by convention.

### 2.2 Ex 4: scalar forward pass (a promotion spike)

- $w_h = 0.5$, $w_x = 1$, $b = 0$, $h_0 = 0$. Demand input (normalised) $x = (1, 0, 0)$: one spike week, then nothing.
- $h_1 = \tanh(1) = 0.762$, $h_2 = \tanh(0.381) = 0.364$, $h_3 = \tanh(0.182) = 0.180$. (S2 rounds at each step, so $h_2 = 0.364$.)
- Message: the memory of the spike **fades** by about half each step. This sets up S3.

### 2.3 Ex 5: one step with a 2-D hidden state

- Vocab {h, e, l, o}. Input "e" = $(0,1,0,0)$, so $\bW_x\bx$ just picks column 2 = $(0, 1)$.
- $\bh_{t-1} = (1, 0)$, $\bW_h = \begin{pmatrix}0.5 & -1\\ 1 & 0.5\end{pmatrix}$, $\bb = \mathbf 0$.
- $\bW_h\bh_{t-1} = (0.5, 1)$; pre-activation $(0.5, 2)$; $\bh_t = (0.462, 0.964)$.
- Point out that a one-hot input means **column lookup**, i.e. an embedding (link to the LLM overview, Section 3).

### 2.4 Ex 6: counting parameters

- General: $n_h(n_h + n_x + 1) + n_y(n_h + 1)$.
- Varty: vocab 2, hidden 3 → $9 + 6 + 3 + 6 + 2 = 26$.
- Karpathy: vocab 4, hidden 3 → $9 + 12 + 3 + 12 + 4 = 40$.
- Note: the count **does not depend on the sequence length $T$**, unlike S1.

### 2.5 Character-level language model (Karpathy "hello")

- Training pairs: h→e, e→l, l→l, l→o. Note that "l" must be followed by "l" once and by "o" once, so the memory is needed.
- **Ex 7 (softmax + loss):** logits at t = 1 (input "h") over (h, e, l, o) = (1.0, 2.2, −3.0, 4.1).
  - $p = (0.038, 0.125, 0.001, 0.837)$. The target is "e", so loss $= -\ln 0.125 = 2.079$.
  - The model is confidently wrong ("o"). Training pushes the "e" logit up.
- Loss over the sequence = the sum of per-step cross-entropies.

### 2.6 Generating text: sampling and temperature

- Loop: sample a token, feed it back in as the next input, repeat. This is the same loop an LLM uses.
- **Ex 8 (temperature):** the same logits divided by $T$:
  - $T=1$: (0.038, 0.125, 0.001, 0.837)
  - $T=0.5$: (0.002, 0.022, 0.000, 0.976), conservative and repetitive.
  - $T=2$: (0.130, 0.238, 0.018, 0.614), more random.
- `notebox`: the "temperature" slider in ChatGPT and other LLMs is exactly this.

### 2.7 Many-to-one for demand forecasting

- Read 52 weeks, use only $\bh_{52}$ → a linear output → the forecast. The loss is MSE (regression, T03 S6).
- Compare with S1: the same model works for 10 weeks or 200 weeks.

### 2.8 What the hidden state stores (Varty toy tasks)

- 1,0,1,0,…: the trained hidden state flips between two patterns.
- 1,1,0,…: the network must tell the **first 1 from the second**, so the hidden state acts as a counter. Show Varty's two hidden vectors (0.72, 0.58, 0.96) vs. (−0.76, 0.89, 0.95) and ask what differs.
- Link: try the interactive page.

---

## S3 Training an RNN and Its Limits (`S3/_training.tex`, intuition only)

### 3.1 Backpropagation through time (BPTT)

- Unroll → a deep feedforward network with **tied weights**. Run ordinary backprop (T03 S4) on it.
- The gradient for $w_h$ is the **sum** of contributions from every time step (the shared weight collects gradients, just like a CNN kernel in T04 S2).
- No full derivation. One figure: red arrows flowing backward through the unrolled chain.

### 3.2 Why the gradient vanishes or explodes

- Going back one step multiplies by $\partial h_t / \partial h_{t-1} = w_h\,(1 - h_t^2)$.
- Going back $k$ steps multiplies $k$ such factors.
- **Ex 9:** using Ex 4, $\partial h_2/\partial h_1 = 0.5(1-0.364^2) = 0.434$ and $\partial h_3/\partial h_2 = 0.484$, so $\partial h_3/\partial h_1 = 0.210$.
- **Ex 10 (powers):** $0.5^{10} = 0.001$, $0.9^{50} = 0.005$, $1.5^{10} = 57.7$.
  - Factor < 1: the gradient **vanishes**, so long-range effects are not learned.
  - Factor > 1: the gradient **explodes**, so training becomes unstable.
- `notebox`: $\tanh' \le 1$, so tanh makes vanishing more likely (link to sigmoid/ReLU in T03).

### 3.3 Long-term dependencies (Olah)

- "The clouds are in the **sky**": a short gap, easy.
- "I grew up in France … I speak fluent **French**": a long gap, hard for a vanilla RNN.
- Demand: a yearly seasonal peak is 52 steps back, so a vanilla RNN struggles to use it.

### 3.4 Practical fixes

- **Gradient clipping** (for explosion). **Ex 11:** $\mathbf g = (3, 4)$, $\|\mathbf g\| = 5$, threshold 1 → $(0.6, 0.8)$. The direction is kept and the length is capped.
- **Truncated BPTT**: backprop only through the last $k$ steps (e.g. 1000 steps in chunks of 50).
- Clipping does **not** fix vanishing. That needs a new cell design (S4).

---

## S4 Gated Cells: LSTM and GRU (`S4/_lstm_gru.tex`)

### 4.1 The idea: a conveyor belt

- Add a **cell state** $C_t$ that runs along the chain with only small, additive changes (Olah).
- **Gates**: sigmoid output in (0, 1) × pointwise multiply = "how much to let through".
- Diagram in Olah's style (yellow = learned layer, pink = pointwise op), redrawn in TikZ.

### 4.2 LSTM equations (one `resultbox`)

- $f_t = \sigma(\bW_f[\bh_{t-1}, \bx_t] + \bb_f)$: forget gate
- $i_t = \sigma(\cdot)$: input gate; $\tilde C_t = \tanh(\cdot)$: candidate
- $C_t = f_t \odot C_{t-1} + i_t \odot \tilde C_t$
- $o_t = \sigma(\cdot)$; $\;h_t = o_t \odot \tanh(C_t)$
- Walk through each gate with Olah's language-model example (subject gender/number).

### 4.3 Ex 12: one LSTM step by hand (scalar)

- Given $C_{t-1} = 2$, $h_{t-1} = 0$, $x_t = 1$. Choose weights so that the pre-activations are $z_f = 2$, $z_i = 0$, $z_C = 1$, $z_o = 1$.
- $f = 0.881$, $i = 0.5$, $\tilde C = 0.762$
- $C_t = 0.881\cdot 2 + 0.5\cdot 0.762 = 2.142$
- $o = 0.731$, $h_t = 0.731\cdot\tanh(2.142) = 0.711$
- Interpretation: most of the old memory is kept and a little new information is added.

### 4.4 Why the LSTM remembers longer (intuition)

- Along the cell path, $\partial C_t/\partial C_{t-1} = f_t$, with no $w_h$ and no $\tanh'$ squashing.
- **Ex 13:** over 50 steps, $f = 0.95$ gives $0.95^{50} = 0.077$, while the vanilla factor 0.5 gives $0.5^{50} \approx 10^{-15}$.
- `patternbox`: an additive path is the same trick as the **ResNet skip connection** (T04 S4), and it reappears in the Transformer.

### 4.5 GRU (a simpler gated cell)

- Two gates, update $z$ and reset $r$, and no separate cell state.
- $h_t = (1 - z_t)\,h_{t-1} + z_t\,\tilde h_t$, with $\tilde h_t = \tanh(W x_t + U(r_t \odot h_{t-1}))$.
- Note the sign convention: some sources swap $z$ and $1-z$. State the convention used.
- **Ex 14 (scalar GRU step):** $h_{t-1} = 0.5$, $x_t = 1$, $z_z = 0 \Rightarrow z = 0.5$, $z_r = 1 \Rightarrow r = 0.731$, $W = U = 1$:
  - $\tilde h = \tanh(1 + 0.731\cdot0.5) = \tanh(1.366) = 0.878$
  - $h_t = 0.5\cdot0.5 + 0.5\cdot0.878 = 0.689$

### 4.6 Ex 15: parameter cost

- Hidden $n = 128$, input $m = 64$. One block costs $n(n+m+1) = 24{,}704$.
- RNN: 1 block = 24,704. GRU: 3 blocks = 74,112. LSTM: 4 blocks = 98,816.

### 4.7 Variants (brief bullets)

- Peephole connections, coupled forget/input gates.
- Greff et al. (2015): the variants perform about the same. Jozefowicz et al. (2015): over 10,000 architectures tested.
- In practice: use an LSTM or a GRU. A GRU is cheaper and often just as good.

---

## S5 From RNNs to Language Models (`S5/_to_llm.tex`)

### 5.1 Deeper and two-way RNNs

- **Stacked**: the output of one RNN layer is the input sequence for the next (Karpathy used 2–3 layers of 512).
- **Bidirectional**: read forward and backward. Good for tagging, but impossible for forecasting the future (no peeking).

### 5.2 Encoder–decoder (seq2seq)

- The encoder reads the input and its final $\bh$ becomes the "summary" vector. The decoder generates the output from it.
- Uses: translation (Google Translate switched to it in 2016); **multi-week demand forecasts** (read 52 weeks, output the next 4).
- Weakness: **bottleneck**. The whole input must fit into one vector.

### 5.3 Attention: look back at every encoder state

- The decoder scores each encoder state, applies softmax, and takes the weighted sum as its "context".
- **Ex 16 (dot-product attention by hand):** decoder query $\mathbf s = (1, 0)$; encoder states $\bh_1 = (1, 0)$, $\bh_2 = (0, 1)$, $\bh_3 = (1, 1)$.
  - Scores: (1, 0, 1). Weights: (0.422, 0.155, 0.422).
  - Context $= (0.845, 0.578)$.
- A bridge sentence: the Transformer keeps attention and **drops the recurrence** (next topic / LLM overview, Section 5).

### 5.4 What RNNs learn (Karpathy)

- Samples during training on _War and Peace_: spaces first, then short words, then longer structure.
- Interpretable neurons: a quote-detector neuron, a URL neuron, a position-in-line neuron.
- Generated Shakespeare, LaTeX and Linux code: impressive style, no real meaning.

### 5.5 Why the field moved on

- **Sequential**: $\bh_{100}$ needs $\bh_1 \dots \bh_{99}$ first, so a GPU cannot parallelise over time.
- **Memory is still limited**, even with gates.
- **Bottleneck** without attention.
- **Ex 17:** a sentence of 1,000 tokens needs how many sequential steps in an RNN (1000) vs. in self-attention (1 layer, all positions at once)?
- Closing `resultbox`: what carries over into LLMs. Next-token prediction, embeddings, softmax sampling with temperature, additive/skip paths, attention.

### 5.6 Optional: PyTorch

- `nn.RNN` / `nn.LSTM` for (a) a char model on a tiny text and (b) many-to-one demand forecasting on a synthetic seasonal series. This matches the PyTorch section at the end of T03 S6.

---

## Open items for later

- Expand S3 into a full hand BPTT derivation if time allows.
- Pick or make a small demand dataset for the S5 PyTorch demo (synthetic seasonal + trend + noise?).
- Decide whether S5's attention part should be shortened if a separate Transformer topic (T06) follows.
- Read the Medium article manually and fold in anything missing.
