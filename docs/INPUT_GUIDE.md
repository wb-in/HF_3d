# Input image guide

![Weak and better inputs with their results](input_guide.png)

## Use
- A 3/4 view showing front, side and depth (head, legs, tail).
- One subject, whole body visible, plain light background, square, with a margin.
- As large and sharp as possible (1024 px or more of real detail).

## Avoid
- Whole turnaround sheets, text, several subjects, cropped parts, strong shadows.
- Flat front views for long or deep subjects.

## Run
1. Put the image in `input/`. Run SF3D with `remove_bg` on and `crop_sheet_front` off.
2. Optional texture pass:

       pip install trimesh numpy scipy pillow opencv-python-headless
       python3 wrap.py download/NAME_sf3d.glb input/NAME.png NAME_wrapped.glb

Hidden sides are guessed, so they stay softer. `wrap.py` changes colors only, not shape.
Tested on one dragon model.
