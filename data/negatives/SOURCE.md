# data/negatives — non-plant photographs (TEST ONLY)

Set (d) of the LeafGate evaluation (Sec 3.7.4). **Never used for training.**

## Source

- **Dataset:** COCO 2017 validation split
- **Images:** http://images.cocodataset.org/zips/val2017.zip
- **Annotations:** http://images.cocodataset.org/annotations/annotations_trainval2017.zip
- **Project:** https://cocodataset.org
- **Citation:** Lin, T.-Y., Maire, M., Belongie, S., Hays, J., Perona, P.,
  Ramanan, D., Dollár, P., Zitnick, C. L. (2014). *Microsoft COCO: Common
  Objects in Context.* ECCV 2014.
- **Downloaded:** 13 December 2026

## Licence

The COCO **annotations** are released by the COCO Consortium under a
**Creative Commons Attribution 4.0** licence.

The **images** are Flickr photographs. The COCO Consortium does not own their
copyright and makes them available subject to the Flickr Terms of Use; the
individual photographs carry their own licences. They are used here only as
input to an offline academic evaluation. No image is redistributed in this
repository — `data/` is excluded by `.gitignore`, and only the list of selected
filenames (`_selection.json`) is kept, so the selection is reproducible from the
original download without republishing anyone's photograph.

## How the 500 were selected

Selection is by COCO **label only**. No colour statistic is used at any point.

That restriction is deliberate and matters. The obvious way to drop "images
where plants fill the frame" would be to threshold the green fraction — but
green fraction is precisely what `LeafGate.assess()` computes. Filtering the
test set that way would build a set guaranteed to be rejected by the gate, and
the measured rejection rate would describe the filter rather than the gate. The
test would be circular and would flatter the gate for nothing.

Pipeline (`src/build_negatives.py`, `build_coco()`, selection seed 42):

1. Start from the 4,952 val2017 images carrying instance annotations.
2. Drop any image labelled **potted plant** or **broccoli** (plants / plant parts).
3. Drop any image carrying a label that in practice guarantees a grass or
   foliage backdrop — field-sport equipment (sports ball, baseball bat and
   glove, tennis racket, frisbee, skis, snowboard, surfboard, kite, skateboard),
   large outdoor animals (horse, sheep, cow, elephant, bear, zebra, giraffe,
   bird) and park benches. 19 categories in total.
4. Require at least one object from a genuinely indoor supercategory — kitchen,
   furniture, electronic, appliance, indoor. This leaves 1,763 images.
   "person" or "vehicle" alone is **not** sufficient: a footballer on a pitch is
   a person, and a parked car may be under trees.
5. Sample 500 at random with seed 42.

## Visual review

Two independent 64-image samples (seeds 0 and 7) were rendered as contact
sheets and inspected by eye, as the brief requires.

A **first pass without step 3** was rejected: roughly one image in six had grass
or foliage filling much of the frame — football and tennis on turf, baseball
outfields, giraffes among trees, benches under canopy. Step 3 was added in
response and the set rebuilt.

After the rebuild, both samples are near-entirely interior scenes. Two or three
frames per 64 retain incidental greenery at the edges (a wooden deck, a tree
behind a wall, a vase of dried stems); none is a frame that plants or grass
dominate. The set was accepted on that basis.

Contact sheets: `artifacts/reports/negatives_contact.png`,
`artifacts/reports/negatives_contact2.png`.

## Separation from training

These are COCO photographs. The `Not_tomato_leaf` training images are DTD
texture photographs (`data/negatives_train/`) plus PlantVillage pepper and
potato leaves — different datasets, different photographers, different capture
conditions. Nothing in this folder, or anything resembling it, is seen during
training.
