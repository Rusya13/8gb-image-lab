# 8 GB Image Lab

Run current open image models on an ordinary gaming PC: an NVIDIA card with **8 GB of VRAM**
and **16 GB of RAM**, Windows 11. One command sets it up and opens a page on your own PC
where you type a prompt, press Generate, and watch the graphics memory, the system RAM and
the clock while it draws.

> **What has been tested (2026-11-26):** Qwen-Image 2.1 Turbo, new pictures and edits, on one
> PC (below). The MOSS-Image and FLUX.2 klein options are in the menu but **have not been run
> yet**. Expect problems with them, and please open an issue if you try them.

It was built for a Below the Headline video that tests the claim "you need a 24 GB card for
modern image models". The numbers below were measured on one RTX 3070. Yours will differ.

<!-- NUMBERS:START -->
## Measured numbers

Qwen-Image 2.1 Turbo (8 steps), RTX 3070 8 GB, 16 GB DDR4-3200, Ryzen 5 5600X, Windows 11,
driver 621.24. A browser open, other programs closed; 0.8 GB of graphics memory in use before
the app started. 26 November 2026. "Time" is the app's "Done in" figure.

| Run | Time | Graphics memory peak |
|---|---|---|
| Loading the model (first picture after starting the app) | about 19 s, before the picture | — |
| New picture, 1024 x 1024, new prompt (7 prompts) | 38–41 s | 6.2–6.9 GB |
| Same prompt, new seed, 1024 x 1024 (the prompt is not read again) | about 20 s | 6.3 GB |
| Same prompt, 512 x 512 / 768 x 768 | 6.1 s / 12 s | 6.4–6.8 GB |
| Same prompt, 1344 x 768 / 768 x 1344 / 1344 x 1344 | 21 s / 21 s / 40 s | 6.3–6.7 GB |
| Edit, 768 x 768 (3 edits) | 31–33 s | 7.1–7.4 GB |
| Edit, 1024 x 1024 (3 edits) | 47–48 s | 8.0–8.1 GB, small spill into system RAM |
| Edit, 768 x 768, with OBS recording (1.4 GB in use before) | 46 s | card full, no slowdown |

All new pictures and the 768 edits came out right. At 1024 one edit (changing the text on a
sign) did nothing, so edit at 768.

**Other programs on the card matter a lot.** An earlier version of the app, tested with
another program holding 3.7 GB of graphics memory in the background, took 199–215 s per 768
edit instead of 134–138 s. Check "Dedicated GPU memory" in Task Manager before you start; it
should be under about 2 GB.

**RAM is the tight part.** Making the 4-bit copies (once) needs most of the 16 GB. In the
first test, with a browser and other apps open, system RAM reached 100% for under a minute
while the text encoder was converted. Nothing crashed. Close what you can for the first run.
<!-- NUMBERS:END -->

## What you need

- Windows 10 or 11, an NVIDIA card with 8 GB of VRAM or more, a current NVIDIA driver.
- 16 GB of RAM. This is the tight part, tighter than the 8 GB of VRAM. Close what you can:
  with a browser and a few apps open the test PC had about 5 GB of RAM free.
- [Python 3.12](https://www.python.org/downloads/) (tick "Add to PATH" in the installer).
- Disk space and patience for the first run. Each model is downloaded at full size from
  Hugging Face and converted once to a small 4-bit copy:

  | Model | Download | 4-bit copy kept | Licence |
  |---|---|---|---|
  | Qwen-Image 2.1 Turbo | about 32 GB | about 10 GB | Qwen Research License: research and evaluation only, **not commercial** |
  | Qwen-Image 2.1 | about 32 GB (18 GB shared with Turbo) | about 10 GB (5 GB shared) | same |
  | MOSS-Image SFT | about 26 GB | about 9 GB | Apache-2.0 |
  | FLUX.2 klein 4B | about 15 GB | about 5 GB | Apache-2.0 |

  Only the model you pick is downloaded. The full-size files stay in the Hugging Face cache
  (`%USERPROFILE%\.cache\huggingface`); delete them there once the 4-bit copy exists if you
  need the space. The 4-bit copies are in `%USERPROFILE%\.cache\8gb-image-lab`.

## Run it

```
git clone https://github.com/Rusya13/8gb-image-lab
cd 8gb-image-lab
.\run.bat
```

Or open the folder in Explorer and double-click `run.bat`. (In PowerShell the `.\` in front is needed.)

Clone it into a short folder such as `C:\demo`. Some of PyTorch's files sit deep inside
`.venv`, and in a long folder path the install fails with "No such file or directory"
(Windows' 260-character path limit).

`run.bat` makes a private Python environment in `.venv`, installs the exact package versions
in `requirements.lock` (about 3 GB), and opens http://127.0.0.1:8188. Pick a model and press
Generate. The first picture with a model takes a long time: the download, then a few minutes
of converting. After that a model loads in seconds.

To edit a picture, choose a file under "Picture to edit" and describe the change.

## Turn a picture into an SVG (optional)

"Make SVG" under the picture turns it into an editable SVG (shapes, paths and real text you
can change or animate) with [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG)
(MIT). It works on any picture: one the lab drew, or one you chose under "Picture to edit".
It does not draw from a prompt.

Set it up once:

```
.\setup-svg.bat
```

That makes a second private environment, `.venv-svg` (about 2.5 GB: the model's own code
needs an older `transformers` than the image models), from `requirements-svg.lock`. The model
itself (6.7 GB) downloads the first time you press Make SVG, and a 4-bit copy is made in
`%USERPROFILE%\.cache\8gb-image-lab\unlimited-svg`.

- **It takes the card on its own.** Make SVG unloads the image model first, and the next
  picture stops the SVG model. Each switch costs a load (about 20 s for the SVG model).
- **Pick what the picture is.** "A drawing, chart or logo" works best; "a photo" samples a
  little (temperature 0.6) so the model does not repeat itself, and comes out as a flat
  illustration of the photo.
- **Time grows with detail.** Measured on the RTX 3070, about 24 tokens a second: a simple
  button 11 s, a logo 36 s, a chart slide 2.5 min, a flat illustration 6 min, a game
  screenshot as a photo 7 min. A busy map did not finish within 30,000 tokens.
- **What fits:** the language model in 4-bit, the image encoder in BF16: about 2.7 GB on the
  card, peaks about 4 GB. Small text and thin lines are often lost or misread.
- The SVGs are saved next to the pictures in `outputs\`.
- If you already run an Unlimited-SVG service on this PC with the same API (`GET /health`,
  `POST /v1/svg`), set `EIGHTGB_SVG_SERVICE=127.0.0.1:<port>` before `run.bat`. The lab then
  sends its pictures there instead of loading a second copy, which would not fit beside it.

## How it fits in 8 GB and 16 GB

1. **4-bit weights.** The transformer (the part that draws) and the text encoder (the part
   that reads your prompt) are converted to 4-bit with bitsandbytes NF4. Qwen-Image's text
   encoder goes from 16.7 GB to 5.2 GB.
2. **One big part at a time, on the card.** The text encoder and the transformer do not fit
   on 8 GB together, so the program loads the encoder, reads the prompt, drops it, and loads
   the transformer. The part that is not in use stays on disk, not in RAM. The same prompt
   with a new seed skips the encoder.
3. **A limit on its own RAM.** Reading a 13 GB model file maps it into memory. The program
   caps its own working set (between 1.2 and 2.2 GB on a 16 GB PC, depending on how much RAM is free at the start) so those pages are handed back as they
   pass through, and it writes its converted files in small pieces, flushing each one.
4. **The VAE decodes in tiles** and waits in system RAM while the transformer draws.
5. **Edits read your picture at the size of the result**, not at 1024 x 1024, and PyTorch's
   unused memory is handed back after the first step.

What happens when it does not fit: on Windows the NVIDIA driver does not stop with "out of
memory". It moves the overflow into system RAM ("shared GPU memory") and everything runs many
times slower. The page shows this as "Spilled into system RAM". If that number grows while a
picture is drawing, pick a smaller size or close other programs that use the card.

## Measure your own PC

```
bench.bat qwen-turbo
bench.bat moss
bench.bat klein
```

Each writes one row per picture to `results\results.csv` (seconds per stage, card memory
before and at the peak, spill into RAM, system RAM before and at the peak) and saves the
pictures in `results\images`.

## Things to know

- It listens on `127.0.0.1` only. Nothing is sent anywhere except the model download from
  huggingface.co.
- MOSS-Image is run with its authors' own pipeline file, downloaded from their model
  repository at a pinned revision. That is code from the model's authors running on your PC.
- Model revisions are pinned in `app/engine.py`, so you get the same files that were measured.
- 4-bit weights are not identical to the full-precision model. Pictures can differ.
- Qwen-Image 2.1's own VAE leaves a faint grid on every picture (a 2-pixel checker and a
  pattern every 16 pixels, visible on skin and fur), with full-precision weights too. This app
  decodes with [madebyollin's texture-fix VAE](https://huggingface.co/madebyollin/texture-fix-vae-for-qwen-image-2.1)
  (a finetune of the same decoder, same licence, 1.35 GB extra download) and then removes most of
  the remaining 16-pixel pattern with `app/degrid.py` (about 2 s per picture). On the test
  pictures the 2-pixel checker is gone and the 16-pixel grid is about 70% weaker.
- Edits: the picture being edited is read at the size of the result (the pipeline's default
  is 1024 x 1024 whatever the output size) and its data stays on the card through all the
  steps. Before this, a 768 edit needed just over 8 GB and took 2 minutes, or 10 to 15 minutes
  with a screen recorder open.
- Cutting the model down does not pay. Removing 4 of the transformer's 32 blocks saves 0.4 GB;
  the first 4 give noise, the last 4 a grainy picture, any others a different picture.
- Check each model's licence before you use its pictures for anything commercial.
- Tested on one PC (RTX 3070, driver 621.24, Windows 11, Python 3.12). No AMD or Intel cards,
  no Linux or macOS.

## Licence

The code in this repository is MIT (see `LICENSE`). The models are not part of it and have
their own licences, listed above.
