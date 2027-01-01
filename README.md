# write-not-attention

I kept seeing context-compression tricks that rank sentences by attention
weight and drop the rest, and it always felt a bit off. Attention tells you
where the model looked. It doesn't tell you what actually got written into
the residual stream, or whether that write had anything to do with the answer
coming out the other end.

Then I read WriteAlign (arXiv:2612.48986, late Dec 2026), which makes exactly
that point and does something neat about it: project each sentence's attention
*writes* onto the gradient of the model's most likely next token, and score
the sentence by how much its writes line up with where the prediction is
heading. One detail I liked — they sum the *absolute* projections across heads
and layers, because contributions of opposite sign would otherwise cancel and
a sentence that mattered a lot in both directions would look like it did
nothing.

I wanted to see how much of the effect is just that sign trick, so I built a
tiny synthetic version where I know the ground truth. No real model, no API
keys, just numpy.

## The setup

Each synthetic document has 120 sentences, 12 of which are evidence. The rest
are distractors (the model stares at them, they write big vectors, but the
writes point orthogonal to the prediction — a vivid irrelevant aside), echoes
(restating the question, so somewhat aligned but no actual evidence), and
filler. Every sentence has an attention weight, 8 head write vectors, and a
token cost. Compress to a budget, measure how much evidence survives.

Four selectors: attention weight, write norm (how much it writes, ignoring
direction), signed projection onto the gradient, and absolute projection —
the WriteAlign score.

## What I got

Evidence recall, 200 documents per number (`python3 demo.py`, ~2s):

```
budget               attention              write norm             signed proj   abs proj (WriteAlign)                  oracle
  10%                    0.058                   0.015                   0.237                   0.558                   0.954
  20%                    0.158                   0.249                   0.330                   0.829                   1.000
  30%                    0.310                   0.641                   0.386                   0.955                   1.000
```

Attention is a bad compressor here, which is partly by construction — I made
the distractors attention magnets. Turning that off (`distractor_attention=1.0`
in the demo) roughly doubles attention's recall and it still loses badly.
Write norm is even worse at tight budgets: the loudest writers are the
distractors. Magnitude without direction is a trap.

The ablation that convinced me the sign thing is real: force every head to
write with the same sign and signed projection jumps from 0.33 to 0.83 at a
20% budget, basically tying the absolute version. At a 25% flip rate it's
already down to 0.70. The absolute score doesn't move at all across those
settings, which is the whole point — it doesn't care how the heads split
their signs. Small surprise in the other direction: with no sign flips and a
loose 30% budget, signed (0.990) actually beats absolute (0.953), because
absolute value also rewards noise that happens to point the wrong way. When
you know the sign convention, throwing it away costs a little.

Honest caveat: the alignment structure is baked into my simulator, so these
numbers don't prove anything about real models — the paper does that part
(they report a 4B compressor ranking first on LongBench at a 1,500-token
budget with two of three readers, and beating full context slightly in one
setup). What the toy does show is the mechanism: if evidence is what lines up
with the prediction gradient, then ranking by where the model looked, or by
how loudly a sentence writes, keeps the wrong sentences, and a signed sum
quietly cancels the right ones.

## Running it

```
pip install -r requirements.txt
python3 demo.py
python3 -m pytest tests -q
```

## TODO

- Swap the synthetic writes for a real small model's attention outputs and
  check whether the sign-cancellation effect shows up at the same size.
- Score by projection per token instead of raw projection — long sentences
  get a free ride in my greedy selection right now.
- Try max-over-heads instead of mean absolute projection; one strong head
  might be the actual signal.
