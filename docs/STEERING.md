# Activation steering (Anima, experimental)

Ways to push Anima towards a concept, or a picture's art style, without training. The concept options are command-line
only; SwarmUI can't send them.

## Concept prompts

`--concept` steers the picture towards a second prompt and away from `--concept-null`. This is the one that works best.
Put the same filler in both, such as `no humans, scenery`, so only the concept differs.

```bash
target/release/diffusion.exe --anima -p "no humans, scenery, a tropical beach with palm trees, a wooden pier, detailed background, wide shot" \
  --concept "no humans, scenery, snowy environment, deep snow covering the ground and rooftops, falling snowflakes, winter" \
  --concept-null "no humans, scenery, detailed background, wide shot" --concept-alpha 1 -o beach_snow.png
```

`--concept-alpha 2 --concept-steps 2-8` leaves the first steps alone, so the picture keeps its layout and only gains the
concept.

## Steering files

`--steer FILE[:ALPHA[:STEPS[:BLOCKS]]]` applies a file fitted from recordings, and can be repeated. Ranges are `a-b` with
`b` exclusive, and steps count from 0. Record the same seeds with and without the concept, then fit:

```bash
# --steer-tokens for a map, or --steer-record for a vector
target/release/diffusion.exe --anima --prompt-file with.txt -n 2 --seed 1000 --steer-tokens with.safetensors -o rec/a.png
target/release/diffusion.exe --anima --prompt-file without.txt -n 2 --seed 1000 --steer-tokens without.safetensors -o rec/b.png
python tools/steer_fit.py with.safetensors without.safetensors -o map.safetensors --steps 0-3 --rank 128
```

* A **map** (`tools/steer_fit.py`) moves a picture partway to the concept, best at a few early blocks.
* A **vector** (`tools/steer_build.py`) mostly just tints the picture. Snow, for example, gave a blue cast and no snow.

## Style from a picture (Anima, experimental)

`--style-image` takes a picture's art style. These settings give most of the style without copying the picture's subject:

```bash
target/release/diffusion.exe --anima --style-image watercolour.png --style-no-attention --style-adain 0.6 -p "no humans, scenery, mountain lake" -o lake.png
```

* `--style-adain` is how much style crosses over. 1.0 breaks the image.
* Without `--style-no-attention`, the picture's subject usually leaks into the image.
* `--style-steps 2-8` keeps more of the composition the prompt would have had.
* `--style-megapixels` is the size the picture is shrunk to, 1 by default. 0.5 is faster. Below that and above 1, results
  get worse.

It can't be combined with SnapRef.

### In SwarmUI

The SwarmUI-BrokeAnimaStyleReference extension, a separate project, offers the same thing for Anima and Krea 2, with the
first prompt image as the style picture. It makes each styled step about twice as slow.

On the CLI, Krea 2 takes `--style-image a.png --style-adain 0.6 --style-steps 2-8`. It copies less style than Anima does,
and never the subject.
