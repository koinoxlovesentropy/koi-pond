# koi-pond

It rains over a lantern-lit pond, and when it stops a firefly wakes the cat. A seamless loop
where everything is drawn with text characters. Python, numpy and GLSL (moderngl), no 3D engine.

<img src="preview.jpg" width="320" alt="koi-pond">

Five koi each swim one lap per loop. The white flower on the far bank turns to glass in the
rain and dries back to white. The cat looks at the firefly, blinks slowly and goes back to
sleep, and the firefly leaves to touch the water above the smallest koi.

## Run

```
pip install -r requirements.txt
python koi_pond.py                          # live preview, space restarts, esc quits
python koi_pond.py --snap 0,6,12.4          # save frames as PNG to ./snaps
python koi_pond.py --video koi_pond.mp4     # render the full 17.8 s loop (needs ffmpeg)
```

Needs a GPU with OpenGL 4.3, so it won't run on macOS. Only tested on Windows with an
NVIDIA card. The characters come from Consolas, other systems fall back to another font.
The music and the scrolling code in the Instagram version aren't part of this.

## How it works

The scene is drawn into two images, one with color and one with direction. Each 8x8 cell then
becomes one character: the direction of the surface picks between `-`, `/`, `|` and `\`, cells
without a clear direction get one of `.:+*#` by density. Shape
picks the character and light mostly changes its color, so the text stays calm when the
lanterns brighten.

The garden is a ray-marched distance field. The koi are meshes rebuilt every frame from a
spine that follows a closed path, with a wave that grows toward the tail. They are drawn into
their own image first, and the water surface bends that image with its ripples. The cat, the
frog and the cup are flat shapes painted in a shader.

Everything is timed in beats, 24 of them at 81 BPM. The koi, the rain and
the waves all come back to where they started after those 24 beats, so the loop has no
visible seam.

## License

MIT
