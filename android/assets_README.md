# app/src/main/assets/

Copy the following here after running `src/optimize.py`:

    c0_fp32.tflite
    c1_int8_ptq.tflite
    c2_int8_qat.tflite
    c3_pruned50_int8.tflite
    labels.txt
    benchmark_leaf.jpg      # one fixed test image for the benchmark harness

`labels.txt` must contain exactly one class name per line, **in the same order
as `data.classes` in configs/config.yaml**. The classifier asserts that the line
count matches the model's output dimension, but it cannot detect a wrong ORDER —
that produces an app which confidently reports the wrong disease for every image.
Generate it from the config rather than typing it:

    python -c "import yaml;print('\n'.join(yaml.safe_load(open('configs/config.yaml'))['data']['classes']))" > labels.txt
