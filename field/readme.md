# Field Computing

**Offline machine learning with natural processes in the physical world.**

Natural systems already compute, measurably, and we can read and use that computation. This is not AI *about* physics ("physical AI") but physics as *part of* the AI: a tree, water or the ground does part of the work, and an everyday device reads it out, offline. "Field" here has a dual meaning: "in the field" and physical fields, such as the motion of trees, water, or the ground. This extends MacLennan's (1999) "field computation", a narrower mathematical model that processes information as spatially continuous arrangements of continuous data.

This repository is a first prototype (v1, December 2026), built from one minute of video of a tree canopy moving in the wind.

[![Still from the demo video: a tree canopy with tracked points, measurements, and a passage written by the tree](images/demo.jpg)](https://kdrive.infomaniak.com/app/share/1698183/48c2ffaf-9c94-4b6e-b444-d541f7603fd0)

▶ **Demo video:** [leaves-field-computing-demo.mp4](https://kdrive.infomaniak.com/app/share/1698183/48c2ffaf-9c94-4b6e-b444-d541f7603fd0) (click the image to play)

## About the project

There is widespread anxiety about cyberattacks and infrastructure going dark. AI's dependence on data centres, the grid and the network concentrate power and creates fragility. I am creating a system that runs locally and offline, on a smartphone or other small, portable device, which senses a physical phenomenon (e.g. wind, water, movement - many other natural processes) and uses such physical processes for computation, feeding a small, local AI model. In "physical reservoir computing" a physical system performs the heavy, nonlinear part of the computation; only a tiny linear readout is trained and runs on the device. So I am offloading much of the computation onto real-world physics, which cuts energy and removes cloud dependence. The natural motion also supplies randomness to generative models. Previous work (Aita 2023) demonstrates the principle, and related work is in "thermodynamic computing" and harnessing the noise inside silicon. I instead harness the noise and dynamics of the world outside it, for free. Applications include (1) places that report on themselves; (2) media situated in a location; (3) generative AI that is tied to a place; (4) agents that run on a landscape; (5) AI that still works when infrastructure fails.

## About the prototype

1. **The canopy as a computing reservoir.** About 120 points on leaves and twigs are tracked frame by frame. In *physical reservoir computing* a physical system performs the heavy, nonlinear part of a computation and only a small linear readout is trained. Each tracked point is one unit of that reservoir; its motion (camera shake removed) is the unit's state.
2. **The canopy as a source of randomness.** The motion is turned into usable random numbers: about **7,000 bits per second** on a conservative estimate.
3. **The tree chooses words.** Every half-second, a hash of the leaf motion just seen picks the next word of a small language model trained on Walt Whitman's *Leaves of Grass* (1855). The same works with a real local language model (tested with Qwen 2.5 3B, offline on a laptop).

Others are building chips that harness the noise *inside* silicon for AI ("thermodynamic computing", e.g. Melanson et al. 2025). Field Computing instead harnesses the noise and dynamics of the world *outside* it.

## Results (from `leaves.mp4`, 59.7 s, outdoors)

| Measure | Value |
|---|---|
| Raw motion samples (1/8-pixel resolution) | 386,436 |
| Min-entropy (NIST SP 800-90B most-common-value estimator) | 2.18 bits per sample |
| Randomness credited (half the estimate, as a margin) | ~7,060 bits/s |
| Sway spectrum, first vs second half (correlation) | 0.88 |

Full figures: `results/canopy_stats.json`. Texts: `results/whitman_passages.txt`, `results/live_passage.txt` (the text in the video, with the time and canopy value behind each word) and `results/llm_passages_qwen2.5-3b.txt`.

## Files

| File | What it does |
|---|---|
| `canopy.py` | Shared tracking code: the canopy as a reservoir (optical flow, camera-shake removal, motion quantisation). |
| `measure_randomness.py` | Estimates the randomness in the motion and saves it (`results/canopy_A.bin`, `canopy_B.bin`, `canopy_stats.json`). |
| `tree_words.py` | The Whitman trigram model and the code that lets the tree make its choices. |
| `write_with_canopy.py` | Writes two passages, one per half-minute of wind. |
| `make_demo_video.py` | Makes the annotated demo video, choosing words live from the motion on screen. |
| `canopy_llm.py` | Lets the canopy choose a local language model's words, via any OpenAI-compatible server (e.g. oMLX). |
| `data/whitman-leaves.txt` | *Leaves of Grass*, public domain (Project Gutenberg, via the NLTK corpus). |

## How to run it

Python 3.10+ and `pip install -r requirements.txt`. For video encoding, `ffmpeg`.

```
python3 measure_randomness.py leaves.mp4 results
python3 write_with_canopy.py results
python3 make_demo_video.py leaves.mp4 out.mp4 results
ffmpeg -i out.mp4 -c:v libx264 -crf 23 -pix_fmt yuv420p -movflags +faststart demo.mp4
```

With a local language-model server running (for example oMLX on a Mac):
```
export OMLX_API_KEY='your-key'
python3 canopy_llm.py --list
python3 canopy_llm.py --model NAME
```

Any video of moving vegetation works in place of `leaves.mp4`; a tripod helps. The source footage is from *Parts of Speech* (Kevin Walker, 2021) and is not included here.

## Limitations

- **No trained readout yet.** There was no wind measurement alongside the footage, so nothing to train the reservoir's readout against. Training and testing it (including an ablation test: does the readout do better on the tree's motion than on the raw input?) is the next milestone.
- **The randomness estimate is optimistic.** The estimator assumes independent samples; neighbouring points and frames are correlated. Full NIST SP 800-90B testing is to come.
- **Not all of it is the tree.** Some randomness comes from the camera's own sensor noise; separating the two needs a comparison with a still scene.
- **Place signatures are a hypothesis.** The sway spectrum is similar in both halves of the clip, but whether it can tell trees apart, or be forged, needs footage of many trees.
- **Local LLM mode.** oMLX does not support continuing a partial reply, so there the canopy seeds each *line*, not each word. The Whitman model shows the word-by-word version.

## Background and references

- Aita, T., Ando, H. & Katori, Y. (2023) Computation harvesting from nature dynamics for predicting wind speed and direction. *PLOS ONE* 18(12): e0295649.
- Fernando, C. & Sojakka, S. (2003) Pattern recognition in a bucket. *Advances in Artificial Life (ECAL 2003)*.
- Tanaka, G. et al. (2019) Recent advances in physical reservoir computing: a review. *Neural Networks* 115: 100–123.
- Dambre, J., Verstraeten, D., Schrauwen, B. & Massar, S. (2012) Information processing capacity of dynamical systems. *Scientific Reports* 2: 514.
- MacLennan, B. J. (1999) Field computation in natural and artificial intelligence. *Information Sciences* 119: 73–89.
- Wright, L. G. et al. (2022) Deep physical neural networks trained with backpropagation. *Nature* 601: 549–555.
- Melanson, D. et al. (2025) Thermodynamic computing system for AI applications. *Nature Communications* 16.
- Solar Protocol (Brain, Nathanson, Piantella): https://solarprotocol.net
- Walker, K. & Fass, J. (2015) De-computation. *NORDES 2015*.

## Credits

Kevin Walker ([Philosophy Machines](https://philosophymachines.com))

Code: MIT licence (see `LICENSE`). *Leaves of Grass*: public domain.
