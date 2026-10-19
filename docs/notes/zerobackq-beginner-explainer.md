# ZeroBack-Q explained for a complete beginner

## The one-sentence version
A satellite runs a small AI model to spot things like clouds, floods and ships in its own photos. Conditions in space keep changing, so the model slowly "sees wrong". ZeroBack-Q is a cheap trick that lets the satellite keep re-tuning one small setting of that model by itself, without retraining it.

## Step 1: Why put AI on a satellite at all?
Satellites take far more pictures than they can send down to Earth. The radio link to ground stations is slow and only available for short windows. So instead of sending every raw image, the satellite looks at its own photos and sends down only what matters ("there's a ship here", "this area is flooded"). This is called **onboard inference**.

## Step 2: Why the AI has to be shrunk
A satellite computer runs on about 2 to 5 watts (less than a phone charger) and has only a few megabytes of fast memory. A normal AI model uses big, precise 32-bit numbers and doesn't fit.

The fix is **quantization**: rounding all the numbers to small 8-bit or 4-bit integers. Think of it like replacing a ruler marked in millimetres with one that only has 16 or 256 marks. Much smaller and faster, slightly less precise.

## Step 3: The hidden setting that breaks
To round numbers onto that coarse ruler, you must decide **where the ruler starts and ends** (the "clipping range"). Anything outside the range gets squashed to the edge; anything inside gets rounded to the nearest mark.

- Range too narrow: big important values get cut off (bad, because ship detections rely on those strong signals).
- Range too wide: most marks sit on empty space, so normal values lose detail.

Today this range is chosen **once, on the ground, before launch**, using clean training photos. Then it is frozen forever.

## Step 4: Why that frozen range goes stale
In orbit, conditions keep shifting: haze and dust in the air, the sun's angle, seasons changing the land, rough or calm seas for radar images. These shift the values flowing through the model, so the frozen ruler no longer fits. Accuracy drops. The paper calls this **orbital domain shift**.

The model's knowledge (its weights) is still fine. It's only the ruler that's wrong.

## Step 5: Why the usual fixes don't work up there
- **Fix it from the ground**: download sample images, recompute, upload new settings. Uses the very bandwidth you were trying to save, and takes days.
- **Retrain onboard**: needs "backpropagation" (the learning step), which needs lots of extra memory and roughly triples the compute. Way beyond a 2 to 5 watt budget.

## Step 6: The idea, ZeroBack-Q
"Zero Back" = zero backpropagation. "Q" = quantization.

While the model processes each image tile normally, ZeroBack-Q quietly keeps a running summary of the numbers it sees in each channel:
- the average,
- how spread out they are,
- whether they lean to one side (skewness),
- roughly where the top 0.1% of values sit.

From those, a simple formula computes a new, better-fitting ruler, which is used **starting from the next tile**. It never changes the model itself, never learns, never stores old images, and needs no help from the ground.

Safety features:
- **Drift guard**: the ruler can only change by about 5% per tile, so one weird image can't throw it off.
- **Dead band**: tiny changes are ignored to avoid pointless jitter.
- **Warm-up**: a correction for the first ~20 tiles so early estimates aren't biased.

Cost: a few numbers per channel (around a megabyte total for a big model) and one extra quick pass over data already in memory.

## Step 7: How they'll test it
- **Data**: Sentinel-2 optical images grouped by how hazy the air is and the sun angle; SSDD and HRSID radar ship images grouped by sea roughness; SpaceNet as a bonus check.
- **Models**: YOLOv8 (finds objects) and ResNet-U-Net (outlines regions), shrunk to 8-bit and 4-bit.
- **Compare** three things on identical images: the full-precision model, the shrunk model with a frozen ruler, and the shrunk model with ZeroBack-Q.
- **Measure**: accuracy, how well the ruler fits, whether the model's confidence is still honest, how fast it adapts, and speed/memory/energy on a small ARM/NPU board standing in for satellite hardware.
- **Headline number**: the "recovery ratio", i.e. what share of lost accuracy ZeroBack-Q wins back (100% = fully recovered).

## Step 8: Where the project stands
This is a **proposal, not a finished result**. The method and test plan are written; no experiments have been run yet. Every expected gain is a hypothesis.

Known limitations the doc admits: tests use ground datasets, not a real orbit; the test board isn't radiation-hardened flight hardware; sudden changes (coastlines, cloud edges) are harder; deep layers give noisy statistics; and the satellite can't tell on its own if its re-tuning went wrong.

## Glossary
- **Inference**: using a trained model to make predictions.
- **Weights**: the model's learned knowledge.
- **Activation**: the intermediate numbers flowing between model layers.
- **Channel**: one "feature detector" inside a layer.
- **Tile**: one chunk of a satellite image processed at a time.
- **PTQ (post-training quantization)**: shrinking a model after training, using sample data to pick the ruler.
- **Backpropagation / gradients**: the expensive learning step this method avoids.
- **EMA (exponential moving average)**: a running average that slowly forgets old values.
- **mAP / mIoU**: standard accuracy scores for detection and segmentation.
