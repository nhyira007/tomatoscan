# data/negatives_train — surface textures (TRAINING only)

Non-plant component of the `Not_tomato_leaf` class (class 11). **Never used for
testing the leaf check** — that is `data/negatives/`, which comes from a
different dataset entirely.

## Source

- **Dataset:** Describable Textures Dataset (DTD), release 1.0.1
- **Archive:** https://thor.robots.ox.ac.uk/~vgg/data/dtd/dtd-r1.0.1.tar.gz
  (the original `https://www.robots.ox.ac.uk/~vgg/data/dtd/download/...` URL
  serves the same 625,239,812-byte file but repeatedly dropped the transfer;
  VGG's `thor` host completed it)
- **Project page:** https://www.robots.ox.ac.uk/~vgg/data/dtd/
- **Citation:** Cimpoi, M., Maji, S., Kokkinos, I., Mohamed, S., Vedaldi, A.
  (2014). *Describing Textures in the Wild.* CVPR 2014.
- **Downloaded:** 13 December 2026
- **Verified:** 625,239,812 bytes, archive opens cleanly, 5,640 JPEG members

## Licence

DTD is distributed by the Visual Geometry Group, University of Oxford, **for
research purposes**. The images themselves were collected from Google and Flickr
and remain the property of their respective copyright holders; VGG does not
claim ownership of them.

Use here is non-commercial academic research (an MEng thesis). No image is
redistributed in this repository — `data/` is excluded by `.gitignore`. Only
`_categories.json`, the list of the 47 category names, is kept.

## Contents

All 47 categories, all 5,640 images, as the brief requires. Files are named
`<category>_<original filename>.jpg` so the category survives the flattening.

banded, blotchy, braided, bubbly, bumpy, chequered, cobwebbed, cracked,
crosshatched, crystalline, dotted, fibrous, flecked, freckled, frilly, gauzy,
grid, grooved, honeycombed, interlaced, knitted, lacelike, lined, marbled,
matted, meshed, paisley, perforated, pitted, pleated, polka-dotted, porous,
potholed, scaly, smeared, spiralled, sprinkled, stained, stratified, striped,
studded, swirly, veined, waffled, woven, wrinkled, zigzagged

## Visual check

A 64-image sample was rendered and inspected
(`artifacts/reports/dtd_contact.png`). It is overwhelmingly surfaces: fabric,
checkerboard, honeycomb, marble, knitwear, wood grain, spiderweb, bubbles.

About 3 images in 64 contain plant matter — dried grass, an ornamental cabbage,
a pressed-leaf pattern. These were **kept deliberately**. The class being
trained is `Not_tomato_leaf`, and an ornamental cabbage is not a tomato leaf, so
the label is correct. Such images are in fact useful: they teach the class that
"green and leafy" does not by itself mean tomato, which is precisely the
confusion the colour gate cannot resolve (see `artifacts/reports/leafgate_eval.md`,
set c, where 709 of 1,752 non-tomato leaves were given a tomato diagnosis).

## Separation from the test set

| | Training (`negatives_train/`) | Testing (`negatives/`) |
|---|---|---|
| Dataset | DTD | COCO 2017 val |
| Content | close-up surface textures | indoor scenes and objects |
| Source | Google / Flickr, curated by VGG | Flickr, curated by COCO Consortium |

Two unrelated datasets with different content, photographers and capture
conditions, so the leaf-check test runs on photographs unlike anything seen in
training. This separation is the point of using two sources rather than
splitting one.

## No segmentation masks are built for these images

Background replacement (`augment.background_replace`) composites a segmented
leaf onto a different background. It is applied to the tomato images and to the
pepper and potato leaves of `Not_tomato_leaf`, but **not** to these textures.

Otsu thresholding on a woven fabric or a cracked wall returns a confident mask
of nothing in particular, and compositing that onto soil would manufacture an
image that is neither a texture nor a leaf — a chimera with no counterpart in
anything a camera would see, labelled as though it were an ordinary photograph
of a surface. That teaches the model about an artefact of the augmentation
rather than about the world.

So `src/segmentation.py build-cache` is run with
`--exclude data/negatives_train`, and these images have no cached mask. With no
mask present, `make_dataset()` passes the image through unaltered, which is the
behaviour wanted. The exclusion count is reported in the cache statistics
(1,138 of the 2,246 class-11 training images at the time of writing).

This is recorded in `DECISIONS.md` as decision 3, and the reasoning is repeated
at the exclusion itself in `src/segmentation.py`.
